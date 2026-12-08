#!/usr/bin/env python3
"""Prepare official Mip-NeRF360 Bonsai for fixed-test Project 4 runs."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import traceback

from PIL import Image


DEFAULT_SOURCE = Path("datasets/Mip-NeRF360/bonsai")


def standard_split(names: list[str]) -> tuple[list[str], list[str]]:
    ordered = sorted(names)
    test = ordered[::8]
    test_set = set(test)
    return [name for name in ordered if name not in test_set], test


def sparse_training_names(names: list[str], count: int = 9) -> list[str]:
    ordered = sorted(names)
    if count < 2 or len(ordered) < count:
        raise ValueError(f"cannot select {count} views from {len(ordered)} inputs")
    indices = [(index * (len(ordered) - 1)) // (count - 1) for index in range(count)]
    selected = [ordered[index] for index in indices]
    if len(set(selected)) != count:
        raise ValueError("even sparse selection produced duplicate views")
    return selected


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(source: Path, output: Path) -> None:
    import pycolmap

    source = source.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state_path = output / "run.json"
    state = {
        "status": "running",
        "scene": "Mip-NeRF360-bonsai",
        "source": str(source),
        "started_at": dt.datetime.now().astimezone().isoformat(),
    }
    write_json(state_path, state)
    try:
        source_images = sorted((source / "images_4").glob("*.JPG"))
        reconstruction = pycolmap.Reconstruction(str(source / "sparse/0"))
        registered = {image.name: image for image in reconstruction.images.values()}
        if len(source_images) != 292 or set(registered) != {
            path.name for path in source_images
        }:
            raise RuntimeError(
                "official images_4 and COLMAP registration must match all 292 views"
            )
        camera = next(iter(reconstruction.cameras.values()))
        if (
            camera.model.name != "PINHOLE"
            or camera.width != 3118
            or camera.height != 2078
        ):
            raise RuntimeError(f"unexpected official camera: {camera}")

        png_names = [path.stem + ".png" for path in source_images]
        train, test = standard_split(png_names)
        sparse = sparse_training_names(train, 9)
        train_dir = output / "init_train/images"
        test_dir = output / "gs_test/images"
        train_dir.mkdir(parents=True)
        test_dir.mkdir(parents=True)
        test_set = set(test)
        for source_path in source_images:
            name = source_path.stem + ".png"
            destination = (test_dir if name in test_set else train_dir) / name
            with Image.open(source_path) as image:
                if image.size != (780, 520):
                    raise RuntimeError(
                        f"unexpected images_4 size for {source_path}: {image.size}"
                    )
                image.convert("RGB").save(destination, compress_level=2)

        references = []
        for index, source_path in enumerate(source_images):
            image = registered[source_path.name]
            c2w = image.cam_from_world().inverse()
            references.append(
                {
                    "cam_id": index,
                    "cam_quat": c2w.rotation.quat.tolist(),
                    "cam_trans": image.projection_center().tolist(),
                    "cx": float(camera.params[2] / camera.width),
                    "cy": float(camera.params[3] / camera.height),
                    "fx": float(camera.params[0] / camera.width),
                    "fy": float(camera.params[1] / camera.height),
                    "image_name": source_path.stem + ".png",
                    "timestamp": index,
                }
            )
        split = {
            "scene": "Mip-NeRF360-bonsai",
            "policy": "standard Mip-NeRF360 every-8th fixed test; test RGB excluded from training",
            "train_images": train,
            "test_images": test,
            "initialization_images": train,
            "sparse_train_images": sparse,
            "sparse_view_count": 9,
        }
        write_json(output / "split.json", split)
        write_json(output / "reference_cameras.json", references)
        write_json(
            output / "source_manifest.json",
            {
                "images": len(source_images),
                "image_names_sha256": hashlib.sha256(
                    "\n".join(p.name for p in source_images).encode()
                ).hexdigest(),
                "colmap": {
                    name: sha256(source / "sparse/0" / name)
                    for name in ("cameras.bin", "images.bin", "points3D.bin")
                },
            },
        )
        state.update(
            status="completed",
            finished_at=dt.datetime.now().astimezone().isoformat(),
            image_size_wh=[780, 520],
            train_count=len(train),
            test_count=len(test),
            sparse_count=len(sparse),
            split=str(output / "split.json"),
            reference_cameras=str(output / "reference_cameras.json"),
        )
        write_json(state_path, state)
    except BaseException:
        state.update(
            status="failed",
            error=traceback.format_exc(),
            finished_at=dt.datetime.now().astimezone().isoformat(),
        )
        write_json(state_path, state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
