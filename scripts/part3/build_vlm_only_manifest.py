#!/usr/bin/env python3
"""Build pseudo supervision masks from Qwen reliability decisions only."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback

import numpy as np
from PIL import Image

try:
    from .vlm_conditioning import normalize_boxes
except ImportError:
    from vlm_conditioning import normalize_boxes


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def portable(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def resolve(path: str | Path, root: Path = ROOT) -> Path:
    value = Path(path)
    return value if value.is_absolute() else Path(root) / value


def _binding(
    source_manifest: Path, decisions_path: Path, minimum_fraction: float
) -> dict:
    return {
        "source_manifest": portable(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "decisions": portable(decisions_path),
        "decisions_sha256": sha256(decisions_path),
        "minimum_fraction": float(minimum_fraction),
        "policy": "qwen_reliability_only_box_complement",
    }


def vlm_only_cache_valid(
    out: Path,
    source_manifest: Path,
    decisions_path: Path,
    minimum_fraction: float = 0.01,
) -> bool:
    try:
        record = json.loads((Path(out) / "run.json").read_text())
        return (
            record.get("status") == "completed"
            and record.get("binding")
            == _binding(Path(source_manifest), Path(decisions_path), minimum_fraction)
            and (Path(out) / "manifest.json").is_file()
            and (Path(out) / "reliability.json").is_file()
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def build_vlm_only_manifest(
    source_manifest: Path,
    decisions_path: Path,
    out: Path,
    minimum_fraction: float = 0.01,
) -> Path:
    source_manifest, decisions_path, out = map(
        lambda value: Path(value).resolve(), (source_manifest, decisions_path, out)
    )
    if not 0 < minimum_fraction <= 1:
        raise ValueError("minimum_fraction must be in (0,1]")
    if out.exists() or out.with_name(out.name + ".writing").exists():
        raise FileExistsError(out)
    temporary = out.with_name(out.name + ".writing")
    temporary.mkdir(parents=True)
    state = {
        "status": "running",
        "started_at": dt.datetime.now().astimezone().isoformat(),
    }
    write(temporary / "run.json", state)
    try:
        source = json.loads(source_manifest.read_text())
        decision_document = json.loads(decisions_path.read_text())
        decisions = decision_document["decisions"]
        expected = {row["name"] for row in source.get("pseudo", [])}
        if not expected.issubset(decisions):
            raise ValueError(f"missing decisions: {sorted(expected - set(decisions))}")
        masks = temporary / "masks"
        masks.mkdir()
        retained, dropped, fractions = [], [], []
        for row in source["pseudo"]:
            name, decision = row["name"], decisions[row["name"]]
            image_path = resolve(row["image"])
            with Image.open(image_path) as image:
                width, height = image.size
            boxes = normalize_boxes(decision, width, height)
            if not decision["keep"]:
                dropped.append(
                    {
                        "name": name,
                        "reason": "vlm_frame_rejection",
                        "confidence": decision["confidence"],
                    }
                )
                continue
            mask = np.ones((height, width), dtype=bool)
            for x1, y1, x2, y2 in boxes:
                mask[y1:y2, x1:x2] = False
            fraction = float(mask.mean())
            if fraction < minimum_fraction:
                dropped.append(
                    {
                        "name": name,
                        "reason": "minimum_vlm_fraction",
                        "fraction": fraction,
                    }
                )
                continue
            mask_path = masks / name
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
            retained.append(
                {
                    **{
                        key: value
                        for key, value in row.items()
                        if key not in {"mask", "mask_sha256"}
                    },
                    "mask": portable(out / "masks" / name),
                    "mask_sha256": sha256(mask_path),
                    "vlm_keep": True,
                    "vlm_confidence": float(decision["confidence"]),
                    "vlm_unreliable_boxes": [list(box) for box in boxes],
                    "vlm_reliable_fraction": fraction,
                }
            )
            fractions.append(fraction)
        if not retained:
            raise RuntimeError("VLM reliability removed every pseudo frame")
        result = {
            **source,
            "pseudo": retained,
            "reliability_policy": "qwen_reliability_only_box_complement",
            "test_rgb_used_for_vlm_or_training_selection": False,
        }
        write(temporary / "manifest.json", result)
        summary = {
            "policy": "qwen_reliability_only_box_complement",
            "source_pseudo_count": len(source["pseudo"]),
            "retained_pseudo_count": len(retained),
            "dropped_by_vlm": sum(
                row["reason"] == "vlm_frame_rejection" for row in dropped
            ),
            "dropped_by_minimum_fraction": sum(
                row["reason"] == "minimum_vlm_fraction" for row in dropped
            ),
            "mean_reliable_fraction": float(np.mean(fractions)),
            "minimum_reliable_fraction": float(np.min(fractions)),
            "maximum_reliable_fraction": float(np.max(fractions)),
            "test_rgb_used": False,
        }
        write(
            temporary / "reliability.json",
            {
                "summary": summary,
                "dropped": dropped,
                "binding": _binding(source_manifest, decisions_path, minimum_fraction),
            },
        )
        shutil.copy2(__file__, temporary / "build_vlm_only_manifest.py.snapshot")
        state.update(
            status="completed",
            finished_at=dt.datetime.now().astimezone().isoformat(),
            binding=_binding(source_manifest, decisions_path, minimum_fraction),
            **summary,
        )
        write(temporary / "run.json", state)
        os.replace(temporary, out)
        return out / "manifest.json"
    except BaseException:
        state.update(
            status="failed",
            failed_at=dt.datetime.now().astimezone().isoformat(),
            error=traceback.format_exc(),
        )
        write(temporary / "run.json", state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum-fraction", type=float, default=0.01)
    args = parser.parse_args()
    print(
        build_vlm_only_manifest(
            args.source_manifest, args.decisions, args.out, args.minimum_fraction
        )
    )


if __name__ == "__main__":
    main()
