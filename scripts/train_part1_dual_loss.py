"""Run the approved official 3DGS loop with isolated test evaluation and wall timings."""

import argparse
import importlib.util
import json
import random
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch

from part1_evaluation import ROOT, GS, Recorder, save, sha

sys.path.insert(0, str(GS))
from arguments import ModelParams, OptimizationParams, PipelineParams
from scene.cameras import Camera
from utils.graphics_utils import focal2fov
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import ssim
from lpipsPyTorch.modules.lpips import LPIPS
from plot_dual_loss import plot_curves
from reference_camera import make_camera, sensor_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    resume_iteration = cfg.get("resume_iteration", 0)
    out = args.run_dir.resolve()
    rec = Recorder(args.config.resolve(), out, "training")
    shutil.copy2(__file__, out / "train_part1_dual_loss.py.snapshot")
    shutil.copy2(ROOT / "scripts/plot_dual_loss.py", out / "plot_dual_loss.py.snapshot")
    rec.state["plot_source_sha256"] = sha(ROOT / "scripts/plot_dual_loss.py")
    rec.state.update(
        training_executed=False,
        runner_sha256=sha(__file__),
        current_iteration=0,
        timing_exclusions=[
            "Python/library startup",
            "prior initialization",
            "timing plots",
        ],
        log_path=str(ROOT / "logs" / (out.name + ".log")),
    )
    active, phase_start = None, None

    def phase(name):
        nonlocal active, phase_start
        torch.cuda.synchronize()
        stamp = time.perf_counter()
        if active is not None:
            times = rec.state["timings_seconds"]
            times[active] = times.get(active, 0.0) + stamp - phase_start
        active, phase_start = name, stamp

    try:
        with rec.stage("input_validation"):
            source = ROOT / cfg["source_scene"]
            bundle_path = ROOT / cfg["test_cameras"]
            bundle = json.loads(bundle_path.read_text())
            split = json.loads((ROOT / cfg["split"]).read_text())
            assert set(p.name for p in (source / "images").glob("*.png")) == set(
                split["train_images"]
            )
            assert {c["image_name"] for c in bundle["cameras"]} == set(
                split["test_images"]
            )
            assert not set(split["train_images"]) & set(split["test_images"])
            assert len(split["train_images"]) == cfg.get(
                "expected_train_images", 267
            ) and len(bundle["cameras"]) == cfg.get("expected_test_images", 39)
            assert (
                subprocess.check_output(
                    ["git", "-C", str(GS), "rev-parse", "HEAD"], text=True
                ).strip()
                == cfg["official_commit"]
            )
            paths = [
                bundle_path,
                ROOT / cfg["split"],
                *sorted((source / "images").glob("*.png")),
                *sorted((source / "sparse/0").glob("*")),
                *sorted((ROOT / cfg["test_images"]).glob("*.png")),
            ]
            if resume_iteration:
                paths.append(ROOT / cfg["resume_checkpoint"])
                assert sha(paths[-1]) == cfg["resume_checkpoint_sha256"]
            save(
                out / "input_manifest.json",
                {str(p): sha(p) for p in paths if p.is_file()},
            )
            p = argparse.ArgumentParser()
            mp, op, pp = ModelParams(p), OptimizationParams(p), PipelineParams(p)
            defaults = p.parse_args([])
            defaults.source_path, defaults.model_path = str(source), str(out / "model")
            defaults.data_device = cfg.get("image_storage_device", "cuda")
            defaults.resolution = (
                1  # Explicitly preserve the approved prepared image dimensions.
            )
            dataset, opt, pipeline = (
                mp.extract(defaults),
                op.extract(defaults),
                pp.extract(defaults),
            )
            opt.iterations = cfg["iterations"]
            assert opt.iterations in (30000, 90000)
            assert (
                opt.position_lr_max_steps == 30000 and opt.densify_until_iter == 15000
            )
            assert not dataset.eval and not dataset.train_test_exp
            save(
                out / "resolved_options.json",
                dict(
                    model=vars(dataset),
                    optimization=vars(opt),
                    pipeline=vars(pipeline),
                    seed=cfg["seed"],
                    evaluation_interval=cfg["evaluation_interval"],
                    save_iterations=cfg["save_iterations"],
                    repeats=1,
                    viewer=False,
                    checkpoint_interval=cfg["checkpoint_interval"],
                    loss_input="unquantized RGB [0,1]; per-view then full-set average",
                    evaluation_input="8-bit PNG RGB [0,1], official metrics, full image",
                ),
            )
        with rec.stage("evaluation_model_loading", gpu=True):
            metric = LPIPS(net_type="vgg", version="0.1").cuda().eval()
            cache = Path(torch.hub.get_dir()) / "checkpoints"
            rec.state["cached_weight_sha256"] = {
                p.name: sha(p) for p in cache.glob("*vgg*") if p.is_file()
            }
        with rec.stage("test_camera_loading", gpu=True):
            test_cameras = []
            for uid, c in enumerate(bundle["cameras"]):
                image = Image.open(ROOT / cfg["test_images"] / c["image_name"]).convert(
                    "RGB"
                )
                assert image.size == tuple(cfg["image_size_wh"])
                k, c2w, w2c = map(
                    np.array, [c["K"], c["camera_to_world"], c["world_to_camera"]]
                )
                test_cameras.append(
                    make_camera(
                        c,
                        image,
                        uid,
                        data_device=cfg.get("image_storage_device", "cuda"),
                    )
                )
            save(
                out / "test_rendering_geometry.json",
                dict(
                    image_storage_device=cfg.get("image_storage_device", "cuda"),
                    target_RGB="Untouched prepared reference sensor image; prediction-only mapping when distortion exists",
                    evaluation_rendering_phase="Includes reference target CPU-to-GPU transfer when CPU image storage is selected",
                    cameras=[
                        dict(
                            image_name=c.image_name,
                            target_size_wh=list(c.original_image.shape[-2:][::-1]),
                            rasterizer_size_wh=[c.image_width, c.image_height],
                            sensor_roundtrip_error_px=getattr(
                                c, "sensor_roundtrip_error_px", None
                            ),
                        )
                        for c in test_cameras
                    ],
                ),
            )
        original = (GS / "train.py").read_text()
        patched = original
        changes = [
            (
                "    first_iter = 0\n",
                '    phase("training_preparation")\n    first_iter = 0\n',
            ),
            (
                "        if network_gui.conn == None:\n",
                '        phase("loop_setup")\n        if network_gui.conn == None:\n',
            ),
            (
                "        iter_start.record()\n",
                '        phase("forward_loss_backward")\n        iter_start.record()\n',
            ),
            (
                "        with torch.no_grad():\n",
                '        phase("logging")\n        with torch.no_grad():\n',
            ),
            (
                "            # Densification\n",
                '            phase("gaussian_management")\n            # Densification\n',
            ),
            (
                "            # Optimizer step\n",
                '            phase("optimizer")\n            # Optimizer step\n',
            ),
        ]
        for before, after in changes:
            if patched.count(before) != 1:
                raise ValueError("Unexpected official source anchor: " + before)
            patched = patched.replace(before, after, 1)
        if resume_iteration:
            anchor = '    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")'
            assert patched.count(anchor) == 1
            patched = patched.replace(
                anchor,
                "    first_iter, viewpoint_stack, viewpoint_indices = restore_full_state(scene, gaussians, opt)\n"
                + anchor,
            )
        # Saving retains its original place in the official loop, with a separate timed phase.
        anchor = "                scene.save(iteration)"
        assert patched.count(anchor) == 1
        patched = patched.replace(
            anchor,
            '                phase("model_saving")\n'
            + anchor
            + '\n                phase("logging")',
        )
        anchor = "            if (iteration in checkpoint_iterations):"
        assert patched.count(anchor) == 1
        patched = patched.replace(
            anchor,
            "            save_resume(iteration, gaussians, viewpoint_indices)\n"
            + anchor,
        )
        (out / "official_train_instrumented.py").write_text(patched)
        rec.state["instrumentation"] = (
            "Official algorithm/order unchanged; phase boundaries synchronize GPU; training_report replaced by isolated test metrics; viewer disabled"
        )
        rec.state["instrumented_source_sha256"] = sha(
            out / "official_train_instrumented.py"
        )
        spec = importlib.util.spec_from_file_location(
            "recorded_official_train", out / "official_train_instrumented.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.phase = phase
        curve = []

        def rng_capture():
            return dict(
                python=random.getstate(),
                numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all(),
            )

        def rng_restore(state):
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"])
            torch.cuda.set_rng_state_all(state["cuda"])

        def restore_full_state(scene, gaussians, opt):
            phase("checkpoint_restoration")
            checkpoint = torch.load(
                ROOT / cfg["resume_checkpoint"],
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            assert checkpoint["iteration"] == resume_iteration
            for key in [
                "official_commit",
                "source_scene",
                "split",
                "test_cameras",
                "test_images",
                "iterations",
                "seed",
                "image_size_wh",
            ]:
                assert checkpoint["config"][key] == cfg[key], key

            def gpu(value):
                if isinstance(value, torch.nn.Parameter):
                    return torch.nn.Parameter(
                        value.detach().cuda(), requires_grad=value.requires_grad
                    )
                if isinstance(value, torch.Tensor):
                    return value.cuda()
                if isinstance(value, dict):
                    return {k: gpu(v) for k, v in value.items()}
                if isinstance(value, tuple):
                    return tuple(gpu(v) for v in value)
                if isinstance(value, list):
                    return [gpu(v) for v in value]
                return value

            gaussians.restore(gpu(checkpoint["gaussians"]), opt)
            gaussians._exposure.data.copy_(checkpoint["exposure"].cuda())
            gaussians.exposure_mapping = checkpoint["exposure_mapping"]
            gaussians.exposure_optimizer.load_state_dict(
                checkpoint["exposure_optimizer"]
            )
            cameras = scene.getTrainCameras()
            by_name = {c.image_name: c for c in cameras}
            names = checkpoint["shuffled_camera_names"]
            assert set(names) == set(by_name) and len(names) == len(cameras)
            cameras[:] = [by_name[n] for n in names]
            remaining = checkpoint["remaining_camera_indices"]
            assert len(set(remaining)) == len(remaining) and all(
                0 <= i < len(cameras) for i in remaining
            )
            for restored, original in zip(
                gaussians.capture()[1:10], checkpoint["gaussians"][1:10]
            ):
                assert torch.equal(restored.detach().cpu(), original.detach())
            assert (
                gaussians.optimizer.state_dict()["state"].keys()
                == checkpoint["gaussians"][10]["state"].keys()
            )
            rng_restore(checkpoint["rng"])
            assert torch.equal(torch.get_rng_state(), checkpoint["rng"]["torch"])
            assert all(
                torch.equal(a, b)
                for a, b in zip(
                    torch.cuda.get_rng_state_all(), checkpoint["rng"]["cuda"]
                )
            )
            rec.state["shuffled_training_camera_names"] = names
            rec.state["resumed_from_iteration"] = resume_iteration
            save(
                out / "resume_validation.json",
                dict(
                    passed=True,
                    iteration=resume_iteration,
                    checkpoint_sha256=sha(ROOT / cfg["resume_checkpoint"]),
                    parameters_exactly_restored=True,
                    optimizer_loaded=True,
                    exposure_loaded=True,
                    camera_order_and_remaining_indices_restored=True,
                    python_numpy_torch_cuda_rng_restored=True,
                    remaining_camera_count=len(remaining),
                    next_iteration=resume_iteration + 1,
                    continuous_uninterrupted_run_equivalence_tested=False,
                ),
            )
            rec.flush()
            phase("training_preparation")
            return resume_iteration, [cameras[i] for i in remaining], list(remaining)

        module.restore_full_state = restore_full_state

        def save_resume(iteration, gaussians, remaining_indices):
            if iteration % cfg["checkpoint_interval"]:
                return
            phase("checkpoint_saving")
            path = out / "checkpoints" / f"{iteration:06d}.pth"
            path.parent.mkdir(exist_ok=True)
            assert not path.exists()
            torch.save(
                dict(
                    iteration=iteration,
                    gaussians=gaussians.capture(),
                    exposure=gaussians._exposure.detach(),
                    exposure_mapping=gaussians.exposure_mapping,
                    exposure_optimizer=gaussians.exposure_optimizer.state_dict(),
                    rng=rng_capture(),
                    remaining_camera_indices=list(remaining_indices),
                    shuffled_camera_names=rec.state["shuffled_training_camera_names"],
                    config=cfg,
                    source_sha256=rec.state["runner_sha256"],
                    boundary="after this iteration optimizer step; last budget iteration follows official skip-update behavior",
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
            if cfg.get("checkpoint_keep_latest"):
                probe = torch.load(path, map_location="cpu", weights_only=False)
                assert (
                    probe["iteration"] == iteration
                    and "rng" in probe
                    and "gaussians" in probe
                )
                del probe
                checkpoints = sorted(path.parent.glob("*.pth"))
                remove = checkpoints[: -cfg["checkpoint_keep_latest"]]
                audit = out / "checkpoint_cleanup.jsonl"
                for old in remove:
                    with audit.open("a") as f:
                        f.write(
                            json.dumps(
                                dict(
                                    path=str(old),
                                    sha256=sha(old),
                                    bytes=old.stat().st_size,
                                    reason="rolling retention after new checkpoint reload verification",
                                )
                            )
                            + "\n"
                        )
                    old.unlink()
            phase("logging")

        module.save_resume = save_resume

        def report(
            writer,
            iteration,
            l1,
            loss,
            l1fun,
            elapsed,
            testing_iterations,
            scene,
            render_func,
            render_args,
            train_test_exp,
        ):
            rec.state["current_iteration"] = iteration
            if "shuffled_training_camera_names" not in rec.state:
                rec.state["shuffled_training_camera_names"] = [
                    c.image_name for c in scene.getTrainCameras()
                ]
            if iteration % 100 == 0:
                with (out / "minibatch_loss.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                iteration=iteration,
                                loss=float(loss.detach()),
                                L1=float(l1.detach()),
                            )
                        )
                        + "\n"
                    )
            if iteration % cfg["evaluation_interval"]:
                return
            phase(None)
            rng = rng_capture()
            train_seconds = sum(
                rec.state["timings_seconds"].get(k, 0.0)
                for k in [
                    "loop_setup",
                    "forward_loss_backward",
                    "logging",
                    "gaussian_management",
                    "optimizer",
                ]
            )
            ev = out / "evaluations" / f"{iteration:06d}"
            ev.mkdir(parents=True, exist_ok=False)
            point = dict(
                iteration=iteration,
                training_seconds=train_seconds,
                gaussian_count=int(scene.gaussians.get_xyz.shape[0]),
            )
            try:
                with torch.no_grad():
                    for label, cameras in [
                        ("train", scene.getTrainCameras()),
                        ("test", test_cameras),
                    ]:
                        rows = []
                        images = ev / label / "renders"
                        if iteration in cfg["save_iterations"]:
                            images.mkdir(parents=True)
                        for camera in cameras:
                            phase(label + "_evaluation_rendering")
                            prediction = sensor_prediction(
                                camera,
                                render_func(camera, scene.gaussians, *render_args)[
                                    "render"
                                ].clamp(0, 1),
                            )
                            target = camera.original_image[None].cuda()
                            phase(label + "_evaluation_loss")
                            l1_value = torch.abs(prediction[None] - target).mean()
                            ss = ssim(prediction[None], target)
                            loss_value = (
                                1 - opt.lambda_dssim
                            ) * l1_value + opt.lambda_dssim * (1 - ss)
                            phase(label + "_evaluation_quantization")
                            quant = (
                                prediction.mul(255)
                                .add(0.5)
                                .clamp(0, 255)
                                .to(torch.uint8)
                            )
                            pred = quant.contiguous().float()[None] / 255
                            if iteration in cfg["save_iterations"]:
                                phase(label + "_evaluation_png_output")
                                Image.fromarray(
                                    quant.permute(1, 2, 0).cpu().numpy()
                                ).save(images / camera.image_name)
                            phase(label + "_evaluation_metrics")
                            rows.append(
                                dict(
                                    image_name=camera.image_name,
                                    loss=float(loss_value),
                                    L1=float(l1_value),
                                    unquantized_SSIM=float(ss),
                                    PSNR=float(psnr(pred, target).mean()),
                                    SSIM=float(ssim(pred, target)),
                                    LPIPS=float(metric(pred, target).mean()),
                                )
                            )
                        phase("evaluation_export")
                        (ev / label).mkdir(exist_ok=True)
                        save(ev / label / "per_view.json", rows)
                        means = {
                            k: float(np.mean([r[k] for r in rows]))
                            for k in [
                                "loss",
                                "L1",
                                "unquantized_SSIM",
                                "PSNR",
                                "SSIM",
                                "LPIPS",
                            ]
                        }
                        means["image_count"] = len(rows)
                        assert len(rows) == len(
                            split["train_images" if label == "train" else "test_images"]
                        )
                        assert all(
                            np.isfinite(means[k])
                            for k in ["loss", "PSNR", "SSIM", "LPIPS"]
                        )
                        save(ev / label / "summary.json", means)
                        point[label] = means
                phase("evaluation_export")
                save(ev / "summary.json", point)
                curve.append(point)
                save(out / "curve.json", curve)
                phase("curve_plotting")
                plot_curves(out)
                phase("evaluation_export")
                rec.state.update(
                    last_evaluation=point,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                )
                rec.flush()
                print("EVALUATION " + json.dumps(point), flush=True)
            finally:
                rng_restore(rng)
            phase("logging")

        module.training_report = report
        # Official safe_state seeds Python, NumPy and Torch to zero after evaluation preparation.
        assert cfg["seed"] == 0
        safe_state(False)
        torch.cuda.reset_peak_memory_stats()
        rec.state["training_executed"] = True
        rec.flush()
        module.training(
            dataset, opt, pipeline, [], cfg["save_iterations"], [], None, -1
        )
        phase(None)
        rec.state["training_optimization_seconds"] = sum(
            rec.state["timings_seconds"].get(k, 0.0)
            for k in [
                "loop_setup",
                "forward_loss_backward",
                "logging",
                "gaussian_management",
                "optimizer",
            ]
        )
        rec.state["completed_iterations"] = cfg["iterations"]
        with rec.stage("final_validation_and_report"):
            assert (
                len(curve)
                == (cfg["iterations"] - resume_iteration) // cfg["evaluation_interval"]
            )
            assert [v["iteration"] for v in curve] == list(
                range(
                    resume_iteration + cfg["evaluation_interval"],
                    cfg["iterations"] + 1,
                    cfg["evaluation_interval"],
                )
            )
            manifest = json.loads((out / "input_manifest.json").read_text())
            assert all(sha(Path(path)) == digest for path, digest in manifest.items())
            expected_saved = list(
                range(
                    resume_iteration + cfg["checkpoint_interval"],
                    cfg["iterations"] + 1,
                    cfg["checkpoint_interval"],
                )
            )
            if cfg.get("checkpoint_keep_latest"):
                expected_saved = expected_saved[-cfg["checkpoint_keep_latest"] :]
            assert all(
                (out / "checkpoints" / f"{i:06d}.pth").is_file() for i in expected_saved
            )
            save(
                out / "validation.json",
                dict(
                    passed=True,
                    evaluation_nodes=len(curve),
                    train_views_per_node=len(split["train_images"]),
                    test_views_per_node=len(split["test_images"]),
                    source_inputs_unchanged=True,
                    all_recovery_checkpoints_present=True,
                    loss_uses_unquantized_rgb=True,
                ),
            )
            lines = [
                f"# {cfg.get('scene','DL3DV-2')} / {cfg.get('initializer','COLMAP')} / {cfg['iterations']//1000}K loss 双曲线",
                "",
                f"状态：训练已完成。训练集 {len(split['train_images'])} 张，测试集 {len(split['test_images'])} 张；{cfg['image_size_wh']}，种子 0，从原始初始化开始。",
                "",
                "[Train/Test loss 双曲线](loss_curves.png)；[逐节点数据](curve.json)；[运行计时](run.json)。",
                "",
                "| 步数 | Train loss | Test loss | Test PSNR | Test SSIM | Test LPIPS |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for v in curve:
                if v["iteration"] in cfg["save_iterations"]:
                    tr, te = v["train"], v["test"]
                    lines.append(
                        f"| {v['iteration']} | {tr['loss']:.6f} | {te['loss']:.6f} | {te['PSNR']:.4f} | {te['SSIM']:.4f} | {te['LPIPS']:.4f} |"
                    )
            lines += [
                "",
                "每千步全量评价；loss 为未量化 RGB 上的 0.8 L1 + 0.2 (1−SSIM)，质量指标采用 PNG 等价量化。",
                "训练视角采用估计相机、测试视角采用对齐参考相机，差距不全等于过拟合。",
                "位置学习率按原 30K 日程衰减，15K 停止增殖；没有把所有日程乘三。",
                "checkpoints/ 包含高斯、优化器、曝光、随机状态及剩余相机索引；恢复入口仍需按该完整状态实现，不能仅加载 PLY 冒充等价续训。",
            ]
            (out / "README.md").write_text("\n".join(lines) + "\n")
        rec.finish("completed")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/report_colmap_timing.py"),
                "--run-dir",
                str(out),
                "--output-dir",
                str(out / "timing_report"),
            ],
            check=True,
        )
    except BaseException:
        import traceback

        if active is not None:
            try:
                phase(None)
            except Exception:
                pass
        if rec.state.get("status") == "completed":
            (out / "report_error.txt").write_text(traceback.format_exc())
        else:
            rec.finish("failed_or_interrupted", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
