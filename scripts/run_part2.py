"""Part 2 Option A with full/sparse training-only inputs and independent evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=["full", "sparse", "both"], default="both")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    prepared = ROOT / config["prepared_scene"]
    split = json.loads((prepared / "split.json").read_text())
    variants = ("full", "sparse") if args.variant == "both" else (args.variant,)
    for variant in variants:
        parent = ROOT / "outputs/part2" / config["slug"] / variant
        train = parent / "train"
        state = train / "run.json"
        if (
            not state.exists()
            or json.loads(state.read_text()).get("status") != "completed"
        ):
            names = (
                split["train_images"]
                if variant == "full"
                else split["sparse_train_images"]
            )
            assert not set(names) & set(split["test_images"])
            images = train / "input/images"
            images.mkdir(parents=True, exist_ok=False)
            manifest = []
            for name in names:
                source = prepared / "init_train/images" / name
                (images / name).symlink_to(source)
                with source.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                manifest.append(dict(name=name, sha256=digest))
            write(train / "input_manifest.json", manifest)
            command = [
                "train.py",
                "-s",
                str(train / "input"),
                "-m",
                str(train / "model"),
                "--downsampling",
                "1",
                "--num_iterations",
                "30",
                "--viewer_mode",
                "none",
                "--da3_model_dir",
                str(ROOT / "weights/da3"),
            ]
            parser_code = (
                "import sys,json;sys.argv="
                + repr(command)
                + ";from args import get_args;print(json.dumps(vars(get_args())))"
            )
            result = subprocess.run(
                [sys.executable, "-c", parser_code],
                cwd=ROOT / "third_party/i3dgs",
                text=True,
                capture_output=True,
                check=True,
            )
            write(train / "resolved_options.json", json.loads(result.stdout))
            subprocess.run(
                [sys.executable, *command], cwd=ROOT / "third_party/i3dgs", check=True
            )
            assert (train / "model/hierarchy.ply").exists() and (
                train / "model/metadata.json"
            ).exists()
            write(
                state,
                dict(
                    status="completed",
                    scene=config["scene"],
                    variant=variant,
                    allocator_result={},
                ),
            )
        if (parent / "eval/validation.json").exists() and json.loads(
            (parent / "eval/validation.json").read_text()
        )["passed"]:
            continue
        evaluation = dict(
            scene=config["scene"],
            variant=variant,
            training_run=str(train),
            training_images=str(train / "input/images"),
            test_images=str(prepared / "gs_test/images"),
            split=str(prepared / "split.json"),
            reference_cameras=config["reference_cameras"],
            image_size_wh=config["image_size_wh"],
        )
        write(parent / "evaluation_config.json", evaluation)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_part2_i3dgs.py"),
                "--config",
                str(parent / "evaluation_config.json"),
                "--run-dir",
                str(parent / "eval"),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
