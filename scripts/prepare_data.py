"""Prepare fixed train/test images and Part 2 sparse lists without pose leakage."""

import argparse
import json
import shutil
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    scene, slug = config["scene"], config["slug"]
    prepared = ROOT / config["prepared_scene"]
    if prepared.exists():
        raise FileExistsError(f"Prepared data already exists: {prepared}")
    if slug == "bonsai":
        from project4.prepare_bonsai import prepare

        prepare(ROOT / config["raw_source"], prepared)
        split = json.loads((prepared / "split.json").read_text())
    else:
        split = json.loads((ROOT / "configs/splits" / f"{slug}.json").read_text())
        for group, names in (
            ("init_train", split["train_images"]),
            ("gs_test", split["test_images"]),
        ):
            destination = prepared / group / "images"
            destination.mkdir(parents=True)
            for name in names:
                source = ROOT / config["raw_source"] / name
                with Image.open(source) as image:
                    image.convert("RGB").resize(
                        config["image_size_wh"], Image.Resampling.LANCZOS
                    ).save(destination / name)
        (prepared / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    if set(split["train_images"]) & set(split["test_images"]):
        raise ValueError("Training and test images overlap")
    # Foundation-model initializers receive only the explicit training-name list.
    source = ROOT / "data" / scene
    (source / "images").mkdir(parents=True)
    shutil.copy2(prepared / "split.json", source / "split.json")
    for group, names in (
        ("init_train", split["train_images"]),
        ("gs_test", split["test_images"]),
    ):
        for name in names:
            (source / "images" / name).symlink_to(prepared / group / "images" / name)
    print(
        json.dumps(
            {
                "scene": scene,
                "train": len(split["train_images"]),
                "test": len(split["test_images"]),
                "sparse": len(split["sparse_train_images"]),
            }
        )
    )


if __name__ == "__main__":
    main()
