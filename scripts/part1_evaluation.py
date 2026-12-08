"""Approved DL3DV-2 reference-camera preparation and checkpoint evaluation.

Explicit config and fresh output directory are mandatory. Never trains a model.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
GS = ROOT / "third_party/gaussian-splatting"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def fit_sim3(x, y):
    """Least-squares y = scale * rotation @ x + translation; no reflection."""
    x, y = np.asarray(x), np.asarray(y)
    xc, yc = x - x.mean(0), y - y.mean(0)
    if len(x) < 3 or np.linalg.matrix_rank(xc) < 2:
        raise ValueError("Degenerate training centers: need >=3 non-collinear centers")
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    r = u @ np.diag(sign) @ vt
    s = (d * sign).sum() / (xc * xc).sum(axis=1).mean()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("Invalid Sim(3) scale")
    t = y.mean(0) - s * r @ x.mean(0)
    return float(s), r, t


def self_check():
    # Known nontrivial transformation catches direction/scale/reflection errors.
    x = np.random.default_rng(0).normal(size=(12, 3))
    r = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    y = 2.7 * x @ r.T + [1.0, -2.0, 3.0]
    s, rr, t = fit_sim3(x, y)
    assert np.allclose(s, 2.7) and np.allclose(rr, r)
    assert np.allclose(s * x @ rr.T + t, y)
    return {
        "known_sim3_recovery": True,
        "max_error": float(np.abs(s * x @ rr.T + t - y).max()),
    }


class Recorder:
    def __init__(self, cfgpath, out, mode):
        out.mkdir(parents=True, exist_ok=False)
        self.out = out
        self.state = dict(
            run_id=out.name,
            type="part1_" + mode,
            status="running",
            started_at=now(),
            command_argv=[sys.executable, *sys.argv],
            cwd=str(Path.cwd()),
            python=sys.version,
            platform=platform.platform(),
            config_sha256=sha(cfgpath),
            source_sha256=sha(__file__),
            timings_seconds={},
            training_executed=False,
        )
        shutil.copy2(cfgpath, out / "config.json")
        shutil.copy2(__file__, out / "part1_evaluation.py.snapshot")
        adapter = ROOT / "scripts/reference_camera.py"
        if adapter.exists():
            shutil.copy2(adapter, out / "reference_camera.py.snapshot")
            self.state["reference_camera_source_sha256"] = sha(adapter)
        self.state["hardware"] = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.state["packages"] = {
            k: importlib.metadata.version(k)
            for k in ["numpy", "scipy", "Pillow", "pycolmap", "torch", "torchvision"]
        }
        self.state["official_git_commit"] = subprocess.check_output(
            ["git", "-C", str(GS), "rev-parse", "HEAD"], text=True
        ).strip()
        self.state["official_source_hashes"] = {
            str(p.relative_to(GS)): sha(p)
            for p in [
                GS / "metrics.py",
                GS / "render.py",
                GS / "scene/cameras.py",
                GS / "gaussian_renderer/__init__.py",
                GS / "utils/image_utils.py",
                GS / "utils/loss_utils.py",
                *sorted((GS / "lpipsPyTorch").rglob("*.py")),
            ]
        }
        self.start = time.perf_counter()
        self.flush()

    def flush(self):
        save(self.out / "run.json", self.state)

    @contextmanager
    def stage(self, name, gpu=False):
        if gpu:
            import torch

            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if gpu:
                torch.cuda.synchronize()
            dt = time.perf_counter() - start
            times = self.state["timings_seconds"]
            times[name] = times.get(name, 0.0) + dt

    def finish(self, status, error=None):
        wall = time.perf_counter() - self.start
        self.state.update(status=status, finished_at=now(), wall_seconds=wall)
        self.state["unallocated_seconds"] = wall - sum(
            self.state["timings_seconds"].values()
        )
        self.state["timing_scope"] = (
            "Non-overlapping wall-clock stages; GPU boundaries synchronized; Python startup excluded"
        )
        self.state["stage_percent"] = {
            k: v / wall * 100 for k, v in self.state["timings_seconds"].items()
        }
        if error:
            self.state["error"] = error
        self.flush()
        with (ROOT / "outputs/experiment_events.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        run_id=self.out.name,
                        status=status,
                        time=now(),
                        run_json=str(self.out / "run.json"),
                    )
                )
                + "\n"
            )


def prepare(cfg, rec):
    import pycolmap

    with rec.stage("input_read_and_validation"):
        split_path, reference, component = (
            ROOT / cfg[k] for k in ["split", "reference_cameras", "component"]
        )
        split = json.loads(split_path.read_text())
        train, test = split["train_images"], split["test_images"]
        assert train and test and not set(train) & set(test)
        ref_list = json.loads(reference.read_text())
        refs = {c["image_name"]: c for c in ref_list}
        assert len(refs) == len(ref_list) and set(train + test) == set(refs)
        model = pycolmap.Reconstruction(str(component))
        estimated = {im.name: im for im in model.images.values()}
        assert set(estimated) == set(train), "Require complete training-only component"
        hashes = {
            str(p): sha(p)
            for p in [split_path, reference, *sorted(component.glob("*.bin"))]
        }
        save(rec.out / "input_manifest.json", hashes)
        save(rec.out / "split.json", split)
    with rec.stage("training_only_sim3_fit_and_validation"):
        checks = self_check()
        x = np.array([refs[n]["cam_trans"] for n in train])
        y = np.array([estimated[n].projection_center() for n in train])
        # Maps reconstruction coordinates -> reference coordinates.
        s, r, t = fit_sim3(x=y, y=x)
        aligned = s * y @ r.T + t
        rmse = float(np.sqrt(np.square(aligned - x).sum(1).mean()))
        save(
            rec.out / "alignment.json",
            dict(
                direction="reconstruction_to_reference",
                scale=s,
                rotation=r.tolist(),
                translation=t.tolist(),
                fit_images=train,
                fit_count=len(train),
                test_used_for_fit=False,
                training_center_fit_rmse=rmse,
                rmse_units="reference translation units; not verified meters",
                self_check=checks,
            ),
        )
    with rec.stage("test_camera_conversion_and_export"):
        w, h = cfg["image_size_wh"]
        cameras = []
        for name in test:
            c = refs[name]
            # Inverse Sim3: C_rec = R.T (C_ref-t)/s; orientations receive R.T only.
            center = r.T @ (np.array(c["cam_trans"]) - t) / s
            rotation_c2w = r.T @ Rotation.from_quat(c["cam_quat"]).as_matrix()
            c2w = np.eye(4)
            c2w[:3, :3], c2w[:3, 3] = rotation_c2w, center
            k = np.array(
                [
                    [c["fx"] * w, 0, c["cx"] * w],
                    [0, c["fy"] * h, c["cy"] * h],
                    [0, 0, 1.0],
                ]
            )
            # Current official camera class assumes centered principal point.
            if "distortion_opencv" not in c and not np.allclose(
                k[:2, 2], [w / 2, h / 2]
            ):
                raise ValueError(
                    "Off-center principal point requires an explicit renderer implementation"
                )
            assert np.allclose(s * r @ center + t, c["cam_trans"])
            assert np.allclose(
                r @ rotation_c2w, Rotation.from_quat(c["cam_quat"]).as_matrix()
            )
            assert np.allclose(rotation_c2w.T @ rotation_c2w, np.eye(3))
            cameras.append(
                dict(
                    image_name=name,
                    width=w,
                    height=h,
                    K=k.tolist(),
                    camera_to_world=c2w.tolist(),
                    world_to_camera=np.linalg.inv(c2w).tolist(),
                    **(
                        {"distortion_opencv": c["distortion_opencv"]}
                        if "distortion_opencv" in c
                        else {}
                    ),
                )
            )
        save(
            rec.out / "test_cameras.json",
            dict(
                scene=cfg.get("scene", "DL3DV-2"),
                cameras=cameras,
                reference_sha256=sha(reference),
                split_sha256=sha(split_path),
                coordinates="reconstruction world; OpenCV camera x right, y down, z forward",
                intrinsics="reference normalized intrinsics multiplied by image dimensions",
                test_rgb_read=False,
                alignment_fit_uses_test=False,
            ),
        )
        save(
            rec.out / "validation.json",
            dict(
                passed=True,
                train_count=len(train),
                test_count=len(test),
                complete_training_component=True,
                test_rgb_read=False,
                test_excluded_from_fit=True,
                synthetic_sim3=checks,
                all_camera_inverse_roundtrips=True,
                principal_points_centered=all(
                    np.allclose([refs[n]["cx"], refs[n]["cy"]], [0.5, 0.5])
                    for n in test
                ),
                camera_rotations_orthonormal=True,
            ),
        )
        (rec.out / "README.md").write_text(
            f"# {cfg.get('scene','DL3DV-2')} 测试相机准备\n\n仅用 {len(train)} 个训练相机中心拟合 Sim(3)，将 {len(test)} 个参考测试相机转换到重建坐标系。"
            "未读取测试 RGB、未训练或渲染模型。\n\n"
            "相机与内参：test_cameras.json；变换：alignment.json；核查：validation.json；计时：run.json。\n"
            "训练中心拟合残差仅为对齐诊断，不作为完整位姿评价。\n"
        )
    rec.state["output"] = str(rec.out / "test_cameras.json")


def evaluate(cfg, rec):
    # Imports and pretrained loading are separately timed and excluded from training.
    with rec.stage("module_loading"):
        sys.path.insert(0, str(GS))
        import torch
        from argparse import ArgumentParser
        from arguments import PipelineParams
        from scene.cameras import Camera
        from scene.gaussian_model import GaussianModel
        from gaussian_renderer import render
        from utils.graphics_utils import focal2fov
        from utils.loss_utils import ssim
        from utils.image_utils import psnr
        from lpipsPyTorch.modules.lpips import LPIPS

        rec.state["torch"] = torch.__version__
        rec.state["official_git_commit"] = subprocess.check_output(
            ["git", "-C", str(GS), "rev-parse", "HEAD"], text=True
        ).strip()
    with rec.stage("input_validation"):
        bundle_path, checkpoint, test_dir = (
            ROOT / cfg[k] for k in ["test_cameras", "point_cloud_ply", "test_images"]
        )
        bundle = json.loads(bundle_path.read_text())
        cameras = bundle["cameras"]
        assert cameras and len({c["image_name"] for c in cameras}) == len(cameras)
        assert {p.name for p in test_dir.glob("*.png")} == {
            c["image_name"] for c in cameras
        }
        save(
            rec.out / "input_manifest.json",
            {
                str(p): sha(p)
                for p in [bundle_path, checkpoint, *sorted(test_dir.glob("*.png"))]
            },
        )
    with rec.stage("model_and_metric_loading", gpu=True):
        gaussians = GaussianModel(3)
        gaussians.load_ply(str(checkpoint))
        metric = LPIPS(net_type="vgg", version="0.1").cuda().eval()
        parser = ArgumentParser()
        group = PipelineParams(parser)
        pipeline = group.extract(parser.parse_args([]))
        background = torch.zeros(3, device="cuda")
        rec.state["metric_implementation"] = {
            "PSNR": "official utils.image_utils.psnr",
            "SSIM": "official utils.loss_utils.ssim",
            "LPIPS": "official lpipsPyTorch VGG 0.1",
            "inputs": "RGB float [0,1] from 8-bit PNG, matching official render.py + metrics.py",
            "spatial_policy": "full image; no crop, mask, exposure fitting, or color correction",
        }
        # Record actual cached pretrained weights used by the official implementation.
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        rec.state["cached_weights"] = {
            p.name: sha(p)
            for p in sorted(cache.glob("*"))
            if p.is_file() and ("vgg" in p.name.lower())
        }
    renders, gt = rec.out / "renders", rec.out / "gt"
    renders.mkdir()
    gt.mkdir()
    values = []
    with torch.inference_mode():
        for uid, c in enumerate(cameras):
            with rec.stage("image_and_camera_preparation", gpu=True):
                name = c["image_name"]
                image = Image.open(test_dir / name).convert("RGB")
                assert image.size == (c["width"], c["height"])
                k, c2w, w2c = map(
                    np.array, [c["K"], c["camera_to_world"], c["world_to_camera"]]
                )
                from reference_camera import make_camera, sensor_prediction

                camera = make_camera(c, image, uid)
            with rec.stage("rendering", gpu=True):
                prediction = sensor_prediction(
                    camera,
                    render(
                        camera,
                        gaussians,
                        pipeline,
                        background,
                        use_trained_exp=False,
                        separate_sh=False,
                    )["render"].clamp(0, 1),
                )
            with rec.stage("png_output", gpu=True):
                # Same round-to-uint8 operation as torchvision save_image.
                quantized = (
                    prediction.mul(255)
                    .add(0.5)
                    .clamp(0, 255)
                    .permute(1, 2, 0)
                    .to("cpu", torch.uint8)
                    .numpy()
                )
                Image.fromarray(quantized).save(renders / name)
                image.save(gt / name)
            with rec.stage("metrics", gpu=True):
                pred = (
                    torch.from_numpy(quantized.copy())
                    .permute(2, 0, 1)
                    .contiguous()
                    .float()
                    .cuda()[None]
                    / 255
                )
                target = camera.original_image[None]
                ps = float(psnr(pred, target).mean())
                # JSON cannot encode infinity: retain explicit perfect-match flag.
                values.append(
                    dict(
                        image_name=name,
                        PSNR=ps if np.isfinite(ps) else None,
                        perfect_match=bool(np.isposinf(ps)),
                        SSIM=float(ssim(pred, target)),
                        LPIPS=float(metric(pred, target).mean()),
                    )
                )
    with rec.stage("result_export"):
        means = {
            k: (
                float(np.mean([v[k] for v in values]))
                if all(v[k] is not None for v in values)
                else None
            )
            for k in ["PSNR", "SSIM", "LPIPS"]
        }
        save(rec.out / "per_view.json", values)
        save(
            rec.out / "summary.json",
            dict(
                scene=cfg.get("scene", "DL3DV-2"),
                image_count=len(values),
                mean=means,
                psnr_infinite=any(v["perfect_match"] for v in values),
                aggregation="arithmetic mean over views; scene means weighted equally across scenes",
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "evaluate"])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["mode"] != args.mode:
        raise ValueError("Config mode mismatch")
    rec = Recorder(args.config.resolve(), args.run_dir.resolve(), args.mode)
    try:
        (prepare if args.mode == "prepare" else evaluate)(cfg, rec)
    except BaseException:
        rec.finish("failed_or_interrupted", traceback.format_exc())
        raise
    else:
        rec.finish("completed")
        print(json.dumps(rec.state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
