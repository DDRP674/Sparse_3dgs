#!/usr/bin/env python3
"""Run the official HAD hallucination scorer on an existing pseudo manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HAD_ROOT = ROOT / "third_party/HAD"
DEFAULT_CHECKPOINT = (
    ROOT
    / "weights/part3/HAD/LVSM_decoder_only_conf_Resi_unet_512/ckpt_0000000000010000.pt"
)
OFFICIAL_CHECKPOINT_SHA256 = (
    "dd272986eaded1eee8058af4cc619ec94c0dab320942e2549db6d1ea84a2acce"
)


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def camera_to_world(row: dict) -> np.ndarray:
    world_to_camera = np.asarray(row.get("world_to_camera"), dtype=np.float64)
    if world_to_camera.shape != (4, 4) or not np.isfinite(world_to_camera).all():
        raise ValueError(f"invalid world_to_camera for {row.get('name')}")
    try:
        result = np.linalg.inv(world_to_camera)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"singular world_to_camera for {row.get('name')}") from error
    if not np.isfinite(result).all():
        raise ValueError(f"non-finite camera_to_world for {row.get('name')}")
    return result


def _intrinsics(row: dict) -> np.ndarray:
    value = np.asarray(row.get("K"), dtype=np.float64)
    if (
        value.shape != (3, 3)
        or not np.isfinite(value).all()
        or value[0, 0] <= 0
        or value[1, 1] <= 0
    ):
        raise ValueError(f"invalid intrinsics for {row.get('name')}")
    return value


def select_nearest_reference_indices(
    real_rows: list[dict], target_row: dict, count: int = 3
) -> list[int]:
    if len(real_rows) < count:
        raise ValueError(f"HAD requires at least {count} real reference views")
    target_center = camera_to_world(target_row)[:3, 3]
    ranked = []
    for index, row in enumerate(real_rows):
        center = camera_to_world(row)[:3, 3]
        distance = float(np.linalg.norm(center - target_center))
        ranked.append((distance, str(row.get("name", "")), index))
    return [index for _, _, index in sorted(ranked)[:count]]


def _resolve_image(root: Path, value: str | Path, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(root) / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing {label}: {path}")
    try:
        with Image.open(path) as image:
            if image.width <= 0 or image.height <= 0:
                raise ValueError(path)
    except OSError as error:
        raise ValueError(f"invalid {label}: {path}") from error
    return path


def _materialize_legacy_raw_render(
    input_run: Path, frame: int, raw_cache: Path
) -> Path:
    """Recover an unpadded raw render from legacy prepared GSFixer inputs."""
    input_run = Path(input_run)
    padded_path = input_run / "input_sequence" / f"{frame:05d}.png"
    preprocessing_path = input_run / "preprocessing.json"
    if not padded_path.is_file() or not preprocessing_path.is_file():
        raise ValueError(
            f"missing raw 3DGS render and legacy crop inputs for frame {frame}: {input_run}"
        )
    crop = read(preprocessing_path).get("crop_xyxy")
    if not isinstance(crop, list) or len(crop) != 4:
        raise ValueError(f"invalid crop_xyxy in {preprocessing_path}")
    with Image.open(padded_path) as padded:
        left, top, right, bottom = map(int, crop)
        if not (
            0 <= left < right <= padded.width and 0 <= top < bottom <= padded.height
        ):
            raise ValueError(
                f"crop_xyxy is outside padded frame in {preprocessing_path}"
            )
        raw = padded.convert("RGB").crop((left, top, right, bottom))
    raw_cache = Path(raw_cache)
    raw_cache.mkdir(parents=True, exist_ok=True)
    destination = raw_cache / f"{frame:05d}.png"
    temporary = raw_cache / f".{frame:05d}.tmp.png"
    raw.save(temporary)
    os.replace(temporary, destination)
    return destination.resolve()


def build_scoring_items(
    manifest: dict,
    root: Path = ROOT,
    input_run: Path | None = None,
    raw_cache: Path | None = None,
) -> list[dict]:
    real_rows = list(manifest.get("real", []))
    if len(real_rows) < 3:
        raise ValueError("HAD requires at least three real rows")
    for row in real_rows:
        camera_to_world(row)
        _intrinsics(row)
        _resolve_image(root, row["image"], "real image")
    items = []
    for row in manifest.get("pseudo", []):
        camera_to_world(row)
        _intrinsics(row)
        restored = _resolve_image(
            root, row.get("source", row.get("image")), "GSFixer restoration"
        )
        raw_value = row.get("raw_render")
        if raw_value is None and input_run is not None:
            frame = int(row["frame"])
            rendered = Path(input_run) / "rendered_rgb" / f"{frame:05d}.png"
            raw_value = (
                rendered
                if rendered.is_file() or raw_cache is None
                else _materialize_legacy_raw_render(input_run, frame, raw_cache)
            )
        if raw_value is None:
            raise ValueError(f"missing raw 3DGS render for {row.get('name')}")
        raw = _resolve_image(root, raw_value, "raw 3DGS render")
        indices = select_nearest_reference_indices(real_rows, row)
        items.append(
            {
                "name": str(row["name"]),
                "row": row,
                "reference_indices": indices,
                "reference_rows": [real_rows[index] for index in indices],
                "reference_images": [
                    _resolve_image(root, real_rows[index]["image"], "real image")
                    for index in indices
                ],
                "hallucinated_image": restored,
                "pred_image": raw,
                "manifest_image": _resolve_image(
                    root, row["image"], "training pseudo image"
                ),
            }
        )
    if not items:
        raise ValueError("manifest contains no pseudo rows to score")
    return items


def letterbox_image_and_intrinsics(
    image: Image.Image,
    intrinsics: np.ndarray,
    width: int = 640,
    height: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    image = image.convert("RGB")
    if width <= 0 or height <= 0:
        raise ValueError("letterbox dimensions must be positive")
    scale = min(width / image.width, height / image.height)
    resized_width = max(1, int(round(image.width * scale)))
    resized_height = max(1, int(round(image.height * scale)))
    offset_x = (width - resized_width) // 2
    offset_y = (height - resized_height) // 2
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(
        image.resize((resized_width, resized_height), Image.Resampling.LANCZOS),
        (offset_x, offset_y),
    )
    transform = np.asarray(
        [
            [scale, 0.0, offset_x + (scale - 1.0) / 2.0],
            [0.0, scale, offset_y + (scale - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return np.asarray(canvas), transform @ np.asarray(intrinsics, dtype=np.float64)


def rescale_intrinsics(
    intrinsics: np.ndarray,
    source_size: tuple[int, int],
    destination_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    destination_width, destination_height = destination_size
    if min(source_width, source_height, destination_width, destination_height) <= 0:
        raise ValueError("image dimensions must be positive")
    scale_x = destination_width / source_width
    scale_y = destination_height / source_height
    transform = np.asarray(
        [
            [scale_x, 0.0, (scale_x - 1.0) / 2.0],
            [0.0, scale_y, (scale_y - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return transform @ np.asarray(intrinsics, dtype=np.float64)


def unletterbox_confidence(
    confidence: np.ndarray, original_size: tuple[int, int]
) -> np.ndarray:
    confidence = np.asarray(confidence, dtype=np.float32)
    if confidence.ndim != 2 or not np.isfinite(confidence).all():
        raise ValueError("confidence must be a finite HxW array")
    original_width, original_height = original_size
    canvas_height, canvas_width = confidence.shape
    scale = min(canvas_width / original_width, canvas_height / original_height)
    resized_width = max(1, int(round(original_width * scale)))
    resized_height = max(1, int(round(original_height * scale)))
    offset_x = (canvas_width - resized_width) // 2
    offset_y = (canvas_height - resized_height) // 2
    cropped = confidence[
        offset_y : offset_y + resized_height, offset_x : offset_x + resized_width
    ]
    if cropped.shape != (original_height, original_width):
        cropped = np.asarray(
            Image.fromarray(cropped, mode="F").resize(
                (original_width, original_height), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
    return np.clip(cropped, 0.0, 1.0)


def scoring_binding(
    source_manifest: Path,
    input_validation: Path,
    result_validation: Path,
    checkpoint: Path,
    had_revision: str,
    items: list[dict] | None = None,
) -> dict:
    binding = {
        "source_manifest": str(Path(source_manifest).resolve()),
        "source_manifest_sha256": sha256(source_manifest),
        "input_validation": str(Path(input_validation).resolve()),
        "input_validation_sha256": sha256(input_validation),
        "result_validation": str(Path(result_validation).resolve()),
        "result_validation_sha256": sha256(result_validation),
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "had_revision": str(had_revision),
    }
    if items is not None:
        binding["image_sha256"] = {
            item["name"]: {
                "restored": sha256(item["hallucinated_image"]),
                "raw_render": sha256(item["pred_image"]),
                "references": [sha256(path) for path in item["reference_images"]],
            }
            for item in items
        }
    return binding


def scoring_cache_valid(
    path: Path, expected_binding: dict, root: Path | None = None
) -> bool:
    try:
        path = Path(path)
        record = read(path / "run.json")
        if (
            record.get("status") != "completed"
            or record.get("binding") != expected_binding
        ):
            return False
        base = Path(root) if root is not None else path
        frames = record.get("frames", {})
        return bool(frames) and all(
            (base / value["confidence"]).is_file() for value in frames.values()
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def _git_revision(had_root: Path) -> str:
    head = Path(had_root) / ".git/HEAD"
    if not head.is_file():
        raise FileNotFoundError(f"HAD Git metadata missing: {had_root}")
    value = head.read_text().strip()
    if value.startswith("ref: "):
        ref = Path(had_root) / ".git" / value[5:]
        if ref.is_file():
            return ref.read_text().strip()
        packed = Path(had_root) / ".git/packed-refs"
        for line in packed.read_text().splitlines() if packed.is_file() else []:
            if line and not line.startswith("#") and line.split(" ", 1)[1] == value[5:]:
                return line.split(" ", 1)[0]
    return value


def _load_official_module(had_root: Path):
    script = Path(had_root) / "scripts/run_lvsm_hallucination.py"
    spec = importlib.util.spec_from_file_location("official_had_scoring", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PROJECT_ROOT = Path(had_root)
    return module


def _initialize_lvsm_model(model_cls, config, checkpoint, device):
    """Initialize released LVSM without relying on its broken ``eval`` return value."""
    model = model_cls(config).to(device)
    model.eval()
    model.load_ckpt(checkpoint)
    return model


def _load_lvsm_compat(module, lvsm_root: Path, checkpoint: Path, device):
    """Equivalent to the official loader, with non-chained model evaluation."""
    lvsm_root = Path(lvsm_root)
    for path in (str(module.PROJECT_ROOT), str(lvsm_root.parent)):
        if path not in sys.path:
            sys.path.append(path)
    config = module.edict(
        module.OmegaConf.load(
            lvsm_root / "configs/LVSM_scene_decoder_only_conf_512.yaml"
        )
    )
    config.training.checkpoint_dir = str(checkpoint)
    model_module, class_name = config.model.class_name.rsplit(".", 1)
    model_cls = module.importlib.import_module(f"LVSM.{model_module}").__dict__[
        class_name
    ]
    return _initialize_lvsm_model(model_cls, config, checkpoint, device)


def _tensor_image(module, path: Path, k: np.ndarray, width: int, height: int, device):
    import torch

    array, transformed_k = letterbox_image_and_intrinsics(
        Image.open(path), k, width, height
    )
    tensor = (
        torch.from_numpy(np.transpose(array, (2, 0, 1)).copy())
        .float()
        .div_(255.0)
        .to(device)
    )
    return tensor, transformed_k.astype(np.float32)


def _fxfycxcy(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k)
    if k.shape != (3, 3):
        raise ValueError(f"expected 3x3 K, got {k.shape}")
    return np.asarray([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=np.float32)


def _score_one(module, model, item: dict, width: int, height: int, device):
    import torch

    reference_images, reference_intrinsics, reference_c2w = [], [], []
    for row, image_path in zip(item["reference_rows"], item["reference_images"]):
        tensor, k = _tensor_image(
            module, image_path, _intrinsics(row), width, height, device
        )
        reference_images.append(tensor)
        reference_intrinsics.append(_fxfycxcy(k))
        reference_c2w.append(camera_to_world(row).astype(np.float32))
    with Image.open(item["manifest_image"]) as manifest_image, Image.open(
        item["hallucinated_image"]
    ) as restored_image, Image.open(item["pred_image"]) as raw_image:
        if restored_image.size != raw_image.size:
            raise ValueError(f"restored/raw size mismatch for {item['name']}")
        target_size = restored_image.size
        target_source_k = rescale_intrinsics(
            _intrinsics(item["row"]), manifest_image.size, target_size
        )
    hallucinated, target_k = _tensor_image(
        module, item["hallucinated_image"], target_source_k, width, height, device
    )
    predicted, _ = _tensor_image(
        module, item["pred_image"], target_source_k, width, height, device
    )
    ref_c2w = torch.from_numpy(np.stack(reference_c2w)).to(device)
    target_c2w = torch.from_numpy(
        camera_to_world(item["row"]).astype(np.float32)[None]
    ).to(device)
    all_c2w = module.preprocess_poses(torch.cat([ref_c2w, target_c2w], dim=0))
    ref_c2w, target_c2w = all_c2w[:3][None], all_c2w[3:][None]
    ref_intr = torch.from_numpy(np.stack(reference_intrinsics))[None].to(device)
    target_intr = torch.from_numpy(_fxfycxcy(target_k)[None])[None].to(device)
    ref_rays_o, ref_rays_d = module.compute_rays(
        ref_c2w, ref_intr, height, width, device
    )
    target_rays_o, target_rays_d = module.compute_rays(
        target_c2w, target_intr, height, width, device
    )
    references = torch.stack(reference_images)[None]
    hallucinated = hallucinated[None, None]
    predicted = predicted[None, None]
    input_dict = module.edict(
        image=references,
        c2w=ref_c2w,
        fxfycxcy=ref_intr,
        ray_o=ref_rays_o.float(),
        ray_d=ref_rays_d.float(),
        image_h_w=[height, width],
        difix3D_image=hallucinated,
        pred_image=predicted,
    )
    target_dict = module.edict(
        c2w=target_c2w,
        fxfycxcy=target_intr,
        ray_o=target_rays_o.float(),
        ray_d=target_rays_d.float(),
        image_h_w=[height, width],
        difix3D_image=hallucinated,
        pred_image=predicted,
    )
    with torch.no_grad():
        result = model.forward_direct(input_dict, target_dict, has_target_image=False)
    confidence = result["difix3D_conf"][0, 0, 0].detach().float().cpu().numpy()
    if confidence.shape != (height, width) or not np.isfinite(confidence).all():
        raise RuntimeError(
            f"invalid HAD confidence for {item['name']}: {confidence.shape}"
        )
    return unletterbox_confidence(confidence, target_size)


def run_scoring(
    items: list[dict],
    out: Path,
    had_root: Path,
    checkpoint: Path,
    width: int,
    height: int,
    device: str,
) -> dict:
    import torch

    module = _load_official_module(had_root)
    model = _load_lvsm_compat(
        module, Path(had_root) / "LVSM", checkpoint, torch.device(device)
    )
    frames = {}
    for index, item in enumerate(items, 1):
        confidence = _score_one(
            module, model, item, width, height, torch.device(device)
        )
        stem = Path(item["name"]).stem
        npy = out / f"confidence_{stem}.npy"
        png = out / f"confidence_{stem}.png"
        np.save(npy, confidence.astype(np.float32))
        Image.fromarray(np.rint(confidence * 255).astype(np.uint8), mode="L").save(png)
        frames[item["name"]] = {
            "confidence": npy.name,
            "preview": png.name,
            "reference_indices": item["reference_indices"],
            "reference_names": [row["name"] for row in item["reference_rows"]],
            "restored_sha256": sha256(item["hallucinated_image"]),
            "raw_render_sha256": sha256(item["pred_image"]),
        }
        print(f"HAD_FRAME {index}/{len(items)} {item['name']}", flush=True)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--result-run", type=Path, required=True)
    parser.add_argument("--had-root", type=Path, default=DEFAULT_HAD_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = dt.datetime.now().astimezone().isoformat()
    try:
        revision = _git_revision(args.had_root)
        if sha256(args.checkpoint) != OFFICIAL_CHECKPOINT_SHA256:
            raise ValueError(
                f"official HAD checkpoint SHA256 mismatch: {args.checkpoint}"
            )
        items = build_scoring_items(
            read(args.source_manifest),
            ROOT,
            args.input_run,
            out.parent / "raw_render_cache",
        )
        binding = scoring_binding(
            args.source_manifest,
            args.input_run / "validation.json",
            args.result_run / "validation.json",
            args.checkpoint,
            revision,
            items,
        )
        frames = run_scoring(
            items,
            out,
            args.had_root,
            args.checkpoint,
            args.width,
            args.height,
            args.device,
        )
        write(
            out / "run.json",
            {
                "status": "completed",
                "started_at": started,
                "finished_at": dt.datetime.now().astimezone().isoformat(),
                "binding": binding,
                "width": args.width,
                "height": args.height,
                "letterbox": "white, aspect-preserving, pixel-center intrinsics",
                "reference_policy": "three nearest real training cameras per target",
                "test_rgb_used": False,
                "frames": frames,
            },
        )
    except BaseException:
        write(
            out / "run.json",
            {
                "status": "failed",
                "started_at": started,
                "failed_at": dt.datetime.now().astimezone().isoformat(),
                "error": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
