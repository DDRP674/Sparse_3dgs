"""COLMAP/VGGT/VGGT-Omega initialization followed by identical 30k 3DGS training."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GS_COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def call(script, *options):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, options)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--initializer", choices=["colmap", "vggt", "omega"], required=True
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    scene, method = cfg["scene"], args.initializer
    prepared = ROOT / cfg["prepared_scene"]
    split = json.loads((prepared / "split.json").read_text())
    out = ROOT / "outputs/part1" / cfg["slug"] / method
    out.mkdir(parents=True, exist_ok=True)
    training = out / "training"
    if (training / "run.json").exists() and json.loads(
        (training / "run.json").read_text()
    ).get("status") == "completed":
        print(f"Already completed: {training}")
        return
    geometry_file = out / "geometry.json"
    if geometry_file.exists():
        geometry = Path(json.loads(geometry_file.read_text())["path"])
    elif method == "colmap":
        config = {
            "scene": scene,
            "raw_source": str(prepared / "init_train/images"),
            "prepared_scene": cfg["prepared_scene"],
            "image_size_wh": cfg["image_size_wh"],
            "expected_training_images": len(split["train_images"]),
        }
        write(out / "colmap_config.json", config)
        sys.path.insert(0, str(ROOT))
        from scripts.project4.run_colmap_baseline import run

        run(out / "colmap_config.json", out / "initialization")
        record = json.loads((out / "initialization/run.json").read_text())
        component = (
            out
            / "initialization/sparse"
            / str(record["stages"]["mapping"]["selected_component"])
        )
        import pycolmap

        geometry = out / "scene"
        pycolmap.undistort_images(
            str(geometry), str(component), str(out / "initialization/images")
        )
        sparse = geometry / "sparse"
        if (sparse / "cameras.bin").exists():
            (sparse / "0").mkdir()
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                shutil.move(str(sparse / name), sparse / "0" / name)
    else:
        before = set(
            (ROOT / "outputs").glob(
                f"*_{scene.lower().replace('-', '')}_{method}_direct"
            )
        )
        call(f"run_{method}_direct.py", "--root", ROOT, "--scene", scene)
        after = (
            set(
                (ROOT / "outputs").glob(
                    f"*_{scene.lower().replace('-', '')}_{method}_direct"
                )
            )
            - before
        )
        if len(after) != 1:
            raise RuntimeError("Expected one foundation-model prediction run")
        prediction = after.pop()
        if json.loads((prediction / "run.json").read_text())["status"] != "completed":
            raise RuntimeError(f"Initialization failed: {prediction}")
        before = set(
            (ROOT / "outputs").glob(
                f"*_{scene.lower().replace('-', '')}_{method}_geometry"
            )
        )
        call(
            f"export_{method}_direct.py",
            "--root",
            ROOT,
            "--scene",
            scene,
            "--prediction-run",
            prediction.name,
        )
        after = (
            set(
                (ROOT / "outputs").glob(
                    f"*_{scene.lower().replace('-', '')}_{method}_geometry"
                )
            )
            - before
        )
        if len(after) != 1:
            raise RuntimeError("Expected one geometry export")
        geometry = after.pop()
        if json.loads((geometry / "run.json").read_text())["status"] != "completed":
            raise RuntimeError(f"Geometry export failed: {geometry}")
        (geometry / "images").mkdir()
        for name in split["train_images"]:
            (geometry / "images" / name).symlink_to(
                prepared / "init_train/images" / name
            )
    write(geometry_file, {"path": str(geometry)})
    cameras_config = {
        "mode": "prepare",
        "scene": scene,
        "split": str(prepared / "split.json"),
        "reference_cameras": cfg["reference_cameras"],
        "component": str(geometry / "sparse/0"),
        "image_size_wh": cfg["image_size_wh"],
    }
    write(out / "cameras_config.json", cameras_config)
    camera_run = out / "test_cameras"
    if not (camera_run / "test_cameras.json").exists():
        call(
            "part1_evaluation.py",
            "prepare",
            "--config",
            out / "cameras_config.json",
            "--run-dir",
            camera_run,
        )
    config = {
        "scene": scene,
        "official_commit": GS_COMMIT,
        "source_scene": str(geometry),
        "test_cameras": str(camera_run / "test_cameras.json"),
        "split": str(prepared / "split.json"),
        "test_images": str(prepared / "gs_test/images"),
        "image_size_wh": cfg["image_size_wh"],
        "expected_train_images": len(split["train_images"]),
        "expected_test_images": len(split["test_images"]),
        "iterations": 30000,
        "seed": 0,
        "evaluation_interval": 1000,
        "save_iterations": [7000, 30000],
        "checkpoint_interval": 10000,
        "checkpoint_keep_latest": 1,
        "image_storage_device": "cpu",
    }
    write(out / "training_config.json", config)
    call(
        "train_part1_dual_loss.py",
        "--config",
        out / "training_config.json",
        "--run-dir",
        training,
    )
    evaluation = dict(
        config,
        mode="evaluate",
        point_cloud_ply=str(
            training / "model/point_cloud/iteration_30000/point_cloud.ply"
        ),
    )
    write(out / "evaluation_config.json", evaluation)
    call(
        "part1_evaluation.py",
        "evaluate",
        "--config",
        out / "evaluation_config.json",
        "--run-dir",
        out / "evaluation",
    )
    pose = dict(cameras_config, relative_baseline_epsilon=1e-6)
    write(out / "pose_config.json", pose)
    call(
        "evaluate_part1_poses.py",
        "--config",
        out / "pose_config.json",
        "--run-dir",
        out / "poses",
    )


if __name__ == "__main__":
    main()
