#!/usr/bin/env python3
"""Attach official HAD-only confidence masks to pseudo-view training rows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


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


def _resolve(path: str | Path, base: Path = ROOT) -> Path:
    result = Path(path)
    if not result.is_absolute():
        result = Path(base) / result
    return result.resolve()


def _record_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def manifest_binding(
    source_manifest: Path, scoring_run: Path, threshold: float
) -> dict:
    source_manifest = Path(source_manifest).resolve()
    scoring_run = Path(scoring_run).resolve()
    scoring_record = read(scoring_run / "run.json")
    frames = scoring_record.get("frames", {})
    confidence_hashes = {}
    for name, record in sorted(frames.items()):
        confidence = _resolve(record["confidence"], scoring_run)
        if not confidence.is_file():
            raise FileNotFoundError(confidence)
        confidence_hashes[name] = sha256(confidence)
    return {
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "scoring_run": str(scoring_run),
        "scoring_run_sha256": sha256(scoring_run / "run.json"),
        "confidence_sha256": confidence_hashes,
        "threshold": float(threshold),
    }


def had_manifest_cache_valid(
    out: Path, source_manifest: Path, scoring_run: Path, threshold: float = 0.9
) -> bool:
    try:
        out = Path(out)
        record = read(out / "run.json")
        return (
            record.get("status") == "completed"
            and record.get("binding")
            == manifest_binding(source_manifest, scoring_run, threshold)
            and (out / "manifest.json").is_file()
            and (out / "reliability.json").is_file()
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def build_had_manifest(
    source_manifest: Path, scoring_run: Path, out: Path, threshold: float = 0.9
) -> Path:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("HAD confidence threshold must be within [0,1]")
    source_manifest = Path(source_manifest).resolve()
    scoring_run = Path(scoring_run).resolve()
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    scoring_record = read(scoring_run / "run.json")
    if (
        scoring_record.get("status") != "completed"
        or scoring_record.get("test_rgb_used") is True
    ):
        raise ValueError("HAD scoring run is incomplete or used test RGB")
    source = read(source_manifest)
    result = copy.deepcopy(source)
    result["pseudo"] = []
    masks = out / "masks"
    masks.mkdir(parents=True)
    frame_records = scoring_record.get("frames", {})
    coverage = []
    dropped = []
    for row in source.get("pseudo", []):
        name = str(row["name"])
        if name not in frame_records:
            raise ValueError(f"HAD score missing for {name}")
        confidence_path = _resolve(frame_records[name]["confidence"], scoring_run)
        confidence = np.load(confidence_path, allow_pickle=False)
        if (
            confidence.ndim != 2
            or not np.isfinite(confidence).all()
            or confidence.min() < 0
            or confidence.max() > 1
        ):
            raise ValueError(f"invalid HAD confidence array for {name}")
        image_path = _resolve(row["image"])
        with Image.open(image_path) as image:
            size = image.size
        binary = confidence > threshold
        mask = Image.fromarray(binary.astype(np.uint8) * 255, mode="L").resize(
            size, Image.Resampling.NEAREST
        )
        mask_array = np.asarray(mask) > 0
        fraction = float(mask_array.mean())
        if not mask_array.any():
            dropped.append({"name": name, "reason": "all_zero_HAD_mask"})
            continue
        destination = masks / name
        mask.save(destination)
        built = copy.deepcopy(row)
        built.pop("mask", None)
        built.pop("reliable_fraction", None)
        built["mask"] = _record_path(destination)
        built["mask_sha256"] = sha256(destination)
        built["had_reliable_fraction"] = fraction
        built["had_confidence_sha256"] = sha256(confidence_path)
        built["had_threshold"] = float(threshold)
        result["pseudo"].append(built)
        coverage.append(fraction)
    summary = {
        "policy": "official_HAD_confidence_only",
        "threshold": float(threshold),
        "source_pseudo_count": len(source.get("pseudo", [])),
        "retained_pseudo_count": len(result["pseudo"]),
        "dropped_all_zero": len(dropped),
        "mean_reliable_fraction": float(np.mean(coverage)) if coverage else 0.0,
        "minimum_reliable_fraction": float(np.min(coverage)) if coverage else 0.0,
        "maximum_reliable_fraction": float(np.max(coverage)) if coverage else 0.0,
        "test_rgb_used": False,
    }
    binding = manifest_binding(source_manifest, scoring_run, threshold)
    write(out / "manifest.json", result)
    write(out / "reliability.json", {"summary": summary, "dropped": dropped})
    write(
        out / "run.json",
        {"status": "completed", "binding": binding, "summary": summary},
    )
    return out / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--scoring-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    print(
        build_had_manifest(
            args.source_manifest, args.scoring_run, args.out, args.threshold
        )
    )


if __name__ == "__main__":
    main()
