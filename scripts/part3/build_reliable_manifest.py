#!/usr/bin/env python3
"""Build an immutable pseudo manifest with geometry-aware reliability masks."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from reliable_pseudo import reliability_mask, reproject_neighbor, robust_upper_bound


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


def attach_mask_records(
    manifest: dict, records: dict[str, dict], root: Path = ROOT
) -> dict:
    """Return a copied manifest whose pseudo rows point at validated mask files."""
    result = copy.deepcopy(manifest)
    names = {row["name"] for row in result["pseudo"]}
    if names != set(records):
        raise ValueError(
            f"mask/pseudo mismatch: missing={sorted(names-set(records))}, extra={sorted(set(records)-names)}"
        )
    fractions = []
    for row in result["pseudo"]:
        record = records[row["name"]]
        source = Path(record["path"])
        manifest_path = Path(record.get("manifest_path", source))
        fraction = float(record["reliable_fraction"])
        if not source.is_file() or not 0 < fraction <= 1:
            raise ValueError(f"invalid reliability mask for {row['name']}")
        row.update(
            mask=str(manifest_path.resolve().relative_to(Path(root).resolve())),
            mask_sha256=sha(source),
            reliable_fraction=fraction,
        )
        fractions.append(fraction)
    result["reliability"] = {
        "policy": "preservation_and_bidirectional_depth_reprojection",
        "thresholds": "trajectory median + 2.5 scaled MAD; fixed 5% R0 depth agreement",
        "mask_loss": "masked residual maps averaged over the full image; influence scales with reliable area",
        "pseudo_count": len(fractions),
        "mean_reliable_fraction": float(np.mean(fractions)),
        "minimum_reliable_fraction": float(np.min(fractions)),
        "maximum_reliable_fraction": float(np.max(fractions)),
        "test_rgb_used": False,
    }
    return result


def attach_partial_mask_records(
    manifest: dict,
    records: dict[str, dict],
    rejected_frames: dict[str, str],
    root: Path = ROOT,
) -> dict:
    """Attach masks while explicitly removing pseudo frames rejected by geometry."""
    all_names = {row["name"] for row in manifest["pseudo"]}
    kept = set(records)
    rejected = set(rejected_frames)
    if not kept or kept & rejected or kept | rejected != all_names:
        raise ValueError(
            f"partial mask partition mismatch: missing={sorted(all_names-kept-rejected)}, "
            f"overlap={sorted(kept&rejected)}, extra={sorted((kept|rejected)-all_names)}"
        )
    filtered_manifest = copy.deepcopy(manifest)
    filtered_manifest["pseudo"] = [
        row for row in filtered_manifest["pseudo"] if row["name"] in kept
    ]
    result = attach_mask_records(filtered_manifest, records, root)
    result["reliability"].update(
        candidate_pseudo_count=len(all_names),
        rejected_count=len(rejected),
        rejected_frames={
            name: rejected_frames[name] for name in sorted(rejected_frames)
        },
    )
    return result


def validate_source_manifest_shape(manifest: dict) -> None:
    round_no = int(manifest.get("round", 0))
    if (
        round_no < 1
        or len(manifest.get("pseudo", [])) != 47
        or len(manifest.get("trajectories", [])) != 1
    ):
        raise ValueError(
            "expected one round>=1 49-frame trajectory with 47 internal pseudo views"
        )
    frames = manifest["trajectories"][0]
    if [row["frame"] for row in frames] != list(range(49)):
        raise ValueError("trajectory frame indices must be exactly 0..48")


def mask_name_for_frame(frames: list[dict], index: int) -> str:
    """Keep the source trajectory's clip identity in reliability artifacts."""
    row = frames[index]
    name = str(row.get("name", ""))
    if row.get("frame") != index or not name.endswith(f"_{index:05d}.png"):
        raise ValueError(f"trajectory frame {index} has inconsistent name {name!r}")
    return name


def load_valid_rgb_array(input_run: Path, index: int, size=(256, 256)) -> np.ndarray:
    """Load an unpadded valid frame, including legacy prepared-input layouts."""
    input_run = Path(input_run)
    valid = input_run / "valid_rgb" / f"{index:05d}.png"
    if valid.is_file():
        image = Image.open(valid).convert("RGB")
    else:
        padded = input_run / "input_sequence" / f"{index:05d}.png"
        preprocessing = input_run / "preprocessing.json"
        if not padded.is_file() or not preprocessing.is_file():
            raise FileNotFoundError(
                f"no valid or reconstructable input RGB for frame {index}: {input_run}"
            )
        crop = json.loads(preprocessing.read_text()).get("crop_xyxy")
        image = Image.open(padded).convert("RGB")
        if not isinstance(crop, list) or len(crop) != 4:
            raise ValueError(f"invalid crop_xyxy in {preprocessing}")
        left, top, right, bottom = map(int, crop)
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError(f"crop_xyxy is outside padded frame in {preprocessing}")
        image = image.crop((left, top, right, bottom))
    return np.array(image.resize(size, Image.Resampling.LANCZOS), dtype=np.uint8).copy()


def _image(path: Path, size) -> torch.Tensor:
    array = np.array(
        Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    ).copy()
    return torch.from_numpy(array).permute(2, 0, 1).float().cuda().div_(255)


def _input_image(input_run: Path, index: int, size) -> torch.Tensor:
    array = load_valid_rgb_array(input_run, index, size)
    return torch.from_numpy(array).permute(2, 0, 1).float().cuda().div_(255)


@torch.no_grad()
def _render_depth(model, row: dict, size, native) -> torch.Tensor:
    core = native.core
    view = native.DensityView(row, with_image=False)
    width, height = size
    xyz, opacity, dc, rest, scaling, rotation = model._prepare_render_params(False, 1.0)
    settings = core.GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        tanfovx=width / (2 * view.K[0, 0]),
        tanfovy=height / (2 * view.K[1, 1]),
        bg=torch.zeros(3, device="cuda"),
        scale_modifier=1.0,
        projmatrix=view.P,
        sh_degree=model.active_sh_degree,
        campos=view.center,
        prefiltered=False,
        debug=False,
    )
    _, inverse_depth, _, _ = core.GaussianRasterizer(settings)(
        xyz,
        torch.zeros_like(xyz),
        torch.sigmoid(opacity),
        dc,
        rest,
        torch.exp(scaling),
        F.normalize(rotation, dim=-1),
        view.view,
    )
    return torch.where(
        inverse_depth > 1e-8,
        inverse_depth.reciprocal(),
        torch.zeros_like(inverse_depth),
    )


def build(
    source_manifest: Path,
    input_run: Path,
    result_run: Path,
    out: Path,
    *,
    load_model=None,
    native=None,
) -> Path:
    started = time.perf_counter()
    source_manifest = source_manifest.resolve()
    input_run = input_run.resolve()
    result_run = result_run.resolve()
    out = out.resolve()
    temporary = out.with_name(out.name + ".writing")
    if out.exists() or temporary.exists():
        raise FileExistsError(out)
    temporary.mkdir(parents=True)
    state = {
        "status": "running",
        "started_at": dt.datetime.now().astimezone().isoformat(),
        "source_manifest": str(source_manifest),
        "input_run": str(input_run),
        "result_run": str(result_run),
        "test_rgb_used": False,
    }
    write(temporary / "run.json", state)
    try:
        manifest = json.loads(source_manifest.read_text())
        validate_source_manifest_shape(manifest)
        frames = manifest["trajectories"][0]
        if (
            not (input_run / "validation.json").is_file()
            or not (result_run / "validation.json").is_file()
        ):
            raise ValueError("input/result validation record missing")

        if native is None:
            import importlib

            source_run = json.loads((source_manifest.parent / "run.json").read_text())
            trainer_path = ROOT / source_run["trainer"]
            sys.path.insert(0, str(trainer_path.parent))
            native = importlib.import_module(trainer_path.stem)
        size = manifest.get("training_size_wh", (256, 256))
        size = tuple(size) if isinstance(size, (list, tuple)) else (size, size)
        if load_model is None:
            load_model = native.dynamic_load
        baseline = ROOT / manifest["baseline"]
        model, optimizer = load_model(baseline)
        restored = [
            _image(result_run / "restored_valid_rgb" / f"{index:05d}.png", size)
            for index in range(49)
        ]
        original = [_input_image(input_run, index, size) for index in range(49)]
        depths = [_render_depth(model, row, size, native) for row in frames]
        del optimizer

        frame_data = []
        rejected_frames = {}
        for index in range(1, 48):
            row = frames[index]
            k = torch.tensor(row["K"], dtype=torch.float32, device="cuda")
            w2c = torch.tensor(
                row["world_to_camera"], dtype=torch.float32, device="cuda"
            )
            warped = []
            valid = []
            for neighbor in (index - 1, index + 1):
                neighbor_row = frames[neighbor]
                image, geometry = reproject_neighbor(
                    depths[index],
                    k,
                    w2c,
                    restored[neighbor],
                    depths[neighbor],
                    torch.tensor(neighbor_row["K"], dtype=torch.float32, device="cuda"),
                    torch.tensor(
                        neighbor_row["world_to_camera"],
                        dtype=torch.float32,
                        device="cuda",
                    ),
                )
                warped.append(image)
                valid.append(geometry)
            preservation = (restored[index] - original[index]).abs().mean(0)
            neighbor_errors = [
                (restored[index] - image).abs().mean(0) for image in warped
            ]
            multiview = torch.maximum(*neighbor_errors)
            geometry = valid[0] & valid[1]
            if not bool(geometry.any()):
                rejected_frames[mask_name_for_frame(frames, index)] = (
                    "no_bidirectional_geometry"
                )
                continue
            frame_data.append((index, preservation, multiview, geometry))

        if not frame_data:
            raise RuntimeError(
                "trajectory has no pseudo frame with bidirectional geometry correspondence"
            )

        all_preservation = torch.cat([item[1][item[3]] for item in frame_data])
        all_multiview = torch.cat([item[2][item[3]] for item in frame_data])
        preservation_bound = robust_upper_bound(all_preservation)
        multiview_bound = robust_upper_bound(all_multiview)
        (temporary / "masks").mkdir()
        records = {}
        rows = []
        final_masks = out / "masks"
        for index, preservation, multiview, geometry in frame_data:
            mask, report = reliability_mask(
                preservation,
                multiview,
                geometry,
                preservation_bound=preservation_bound,
                multiview_bound=multiview_bound,
            )
            if not bool(mask.any()):
                rejected_frames[mask_name_for_frame(frames, index)] = (
                    "empty_reliability_mask"
                )
                continue
            name = mask_name_for_frame(frames, index)
            path = temporary / "masks" / name
            Image.fromarray(mask.byte().mul(255).cpu().numpy()).save(path)
            records[name] = {
                "path": path,
                "manifest_path": final_masks / name,
                "reliable_fraction": report["reliable_fraction"],
            }
            rows.append({"name": name, "frame": index, **report})

        filtered = attach_partial_mask_records(manifest, records, rejected_frames)
        filtered["reliability"].update(
            preservation_bound=float(preservation_bound),
            multiview_bound=float(multiview_bound),
            source_manifest=str(source_manifest.relative_to(ROOT)),
            source_manifest_sha256=sha(source_manifest),
        )
        write(temporary / "manifest.json", filtered)
        write(
            temporary / "reliability.json",
            {
                "summary": filtered["reliability"],
                "frames": rows,
                "rejected_frames": rejected_frames,
            },
        )

        retained_indices = [row["frame"] for row in rows]
        selected = [
            retained_indices[int(value)]
            for value in np.linspace(
                0, len(retained_indices) - 1, min(5, len(retained_indices))
            )
        ]
        sheet = Image.new("RGB", (256 * len(selected), 286), "white")
        draw = ImageDraw.Draw(sheet)
        by_name = {row["name"]: row for row in rows}
        for column, index in enumerate(selected):
            rgb = (
                Image.open(result_run / "restored_valid_rgb" / f"{index:05d}.png")
                .convert("RGB")
                .resize((256, 256), Image.Resampling.LANCZOS)
            )
            name = mask_name_for_frame(frames, index)
            mask = (
                Image.open(temporary / "masks" / name)
                .convert("L")
                .resize(rgb.size, Image.Resampling.NEAREST)
            )
            dark = Image.new("RGB", rgb.size, (20, 20, 20))
            sheet.paste(Image.composite(rgb, dark, mask), (column * 256, 30))
            fraction = by_name[name]["reliable_fraction"]
            draw.text(
                (column * 256 + 4, 6),
                f"frame {index:02d} reliable {fraction:.1%}",
                fill="black",
            )
        sheet.save(temporary / "mask_contact_sheet.jpg")
        shutil.copy2(__file__, temporary / "builder.py.snapshot")
        shutil.copy2(
            Path(__file__).with_name("reliable_pseudo.py"),
            temporary / "reliable_pseudo.py.snapshot",
        )
        state.update(
            status="completed",
            finished_at=dt.datetime.now().astimezone().isoformat(),
            wall_seconds=time.perf_counter() - started,
            mean_reliable_fraction=filtered["reliability"]["mean_reliable_fraction"],
            preservation_bound=float(preservation_bound),
            multiview_bound=float(multiview_bound),
        )
        write(temporary / "run.json", state)
        del model, restored, original, depths
        torch.cuda.empty_cache()
        os.replace(temporary, out)
        return out / "manifest.json"
    except BaseException:
        state.update(
            status="failed",
            error=traceback.format_exc(),
            finished_at=dt.datetime.now().astimezone().isoformat(),
        )
        write(temporary / "run.json", state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--result-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source_manifest, args.input_run, args.result_run, args.out))


if __name__ == "__main__":
    main()
