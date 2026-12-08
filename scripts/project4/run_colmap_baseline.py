#!/usr/bin/env python3
"""Run one approved training-only COLMAP reconstruction."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.project4.completion_common import atomic_write_json


def resolve_raw_source(config: dict[str, Any]) -> Path:
    configured = config.get("raw_source")
    if configured:
        return Path(configured)
    raise ValueError("raw_source must point to the training RGB directory")


def now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def stage_training_images(
    source: Path, split_path: Path, destination: Path, size_wh: tuple[int, int]
) -> list[str]:
    split = json.loads(Path(split_path).read_text())
    names = list(split["train_images"])
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name in names:
        input_path = Path(source) / name
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        output_path = destination / name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(input_path) as image:
            if image.size == size_wh:
                shutil.copy2(input_path, output_path)
            else:
                image.convert("RGB").resize(size_wh, Image.Resampling.LANCZOS).save(
                    output_path
                )
    return names


def choose_component(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    if not inventory:
        raise ValueError("COLMAP produced no reconstruction components")
    return max(inventory, key=lambda row: (row["registered_images"], row["points3D"]))


def run(config_path: Path, output: Path) -> None:
    import pycolmap

    config_path = config_path.resolve()
    config = json.loads(config_path.read_text())
    scene = config["scene"]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "scene": scene,
        "config": str(config_path),
        "started_at": now(),
        "stages": {},
    }
    run_path = output / "run.json"

    def flush() -> None:
        state["updated_at"] = now()
        atomic_write_json(run_path, state)

    flush()
    started = time.monotonic()
    try:
        image_path = output / "images"
        split_path = ROOT / config["prepared_scene"] / "split.json"
        names = stage_training_images(
            resolve_raw_source(config),
            split_path,
            image_path,
            tuple(config["image_size_wh"]),
        )
        expected = config.get("expected_training_images")
        if expected is None:
            expected = len(json.loads(split_path.read_text())["train_images"])
        if len(names) != expected:
            raise ValueError(
                f"expected {expected} training images, staged {len(names)}"
            )
        state["stages"]["staging"] = {"status": "completed", "images": len(names)}
        flush()

        database = output / "database.db"
        extract_started = time.monotonic()
        pycolmap.extract_features(
            database,
            image_path,
            image_names=names,
            camera_mode=pycolmap.CameraMode.SINGLE,
            device=pycolmap.Device.cpu,
        )
        state["stages"]["feature_extraction"] = {
            "status": "completed",
            "wall_seconds": time.monotonic() - extract_started,
        }
        flush()

        match_started = time.monotonic()
        pycolmap.match_sequential(database, device=pycolmap.Device.cpu)
        state["stages"]["sequential_matching"] = {
            "status": "completed",
            "wall_seconds": time.monotonic() - match_started,
        }
        flush()

        sparse_path = output / "sparse"
        mapping_started = time.monotonic()
        reconstructions = pycolmap.incremental_mapping(
            database, image_path, sparse_path
        )
        inventory = []
        for component, reconstruction in sorted(reconstructions.items()):
            inventory.append(
                {
                    "component": int(component),
                    "registered_images": len(reconstruction.images),
                    "points3D": len(reconstruction.points3D),
                }
            )
        selected = choose_component(inventory)
        state["stages"]["mapping"] = {
            "status": "completed",
            "wall_seconds": time.monotonic() - mapping_started,
            "components": inventory,
            "selected_component": selected["component"],
        }
        state.update(
            status="completed",
            finished_at=now(),
            wall_seconds=time.monotonic() - started,
            training_images=len(names),
        )
        flush()
    except BaseException:
        state.update(
            status="failed",
            finished_at=now(),
            wall_seconds=time.monotonic() - started,
            error=traceback.format_exc(),
        )
        flush()
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
