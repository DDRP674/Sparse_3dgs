"""Independent registered-keyframe pose and fixed-reference-view evaluation."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from part1_evaluation import ROOT, GS, Recorder, fit_sim3, save, sha, self_check

I3 = ROOT / "third_party/i3dgs"
sys.path.insert(0, str(I3))
from scene.scene_model import SceneModel
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


def training_image_path(root, cfg, name):
    configured = cfg.get("training_images")
    base = (
        Path(configured)
        if configured
        else root / "data/prepared/part1_B_v2" / cfg["scene"] / "init_train/images"
    )
    if not base.is_absolute():
        base = root / base
    return base / name


def test_image_path(root, cfg, name):
    configured = cfg.get("test_images")
    base = (
        Path(configured)
        if configured
        else root / "data/prepared/part1_B_v2" / cfg["scene"] / "gs_test/images"
    )
    if not base.is_absolute():
        base = root / base
    return base / name


def gs_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def projection(K, w, h, znear=0.01, zfar=10000.0):
    # CUDA ndc2Pix = ((ndc+1)*size-1)/2; honor K's pixel centers exactly.
    P = np.zeros((4, 4))
    P[0, 0] = 2 * K[0, 0] / w
    P[1, 1] = 2 * K[1, 1] / h
    P[0, 2] = 2 * (K[0, 2] + 0.5) / w - 1
    P[1, 2] = 2 * (K[1, 2] + 0.5) / h - 1
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -zfar * znear / (zfar - znear)
    P[3, 2] = 1
    return P


@torch.no_grad()
def render_reference(model, K, w, h, w2c):
    view = torch.tensor(w2c, dtype=torch.float32, device="cuda").T.contiguous()
    center = -(view[:3, :3] @ view[3, :3])
    model.hierarchy.update_cut_for_test(center, model.render_tau)
    with model.lock:
        xyz, opacity, dc, rest, scaling, rotation = model._prepare_render_params(
            False, 1.0
        )
        P = torch.tensor(
            projection(K, w, h), dtype=torch.float32, device="cuda"
        ).T.contiguous()
        tx, ty = w / (2 * K[0, 0]), h / (2 * K[1, 1])
        default_K = np.array(
            [
                [model.f.item(), 0, (w - 1) / 2],
                [0, model.f.item(), (h - 1) / 2],
                [0, 0, 1.0],
            ]
        )
        if (
            w == model.width
            and h == model.height
            and np.allclose(K, default_K, atol=1e-8, rtol=0)
        ):
            P = model.projection_matrix
            tx, ty = model.tanfovx, model.tanfovy
        settings = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=tx,
            tanfovy=ty,
            bg=torch.zeros(3, device="cuda"),
            scale_modifier=1.0,
            projmatrix=P,
            sh_degree=model.active_sh_degree,
            campos=center,
            prefiltered=False,
            debug=False,
        )
        image, *_ = GaussianRasterizer(settings)(
            xyz,
            torch.zeros_like(xyz),
            torch.sigmoid(opacity),
            dc,
            rest,
            torch.exp(scaling),
            F.normalize(rotation, dim=-1),
            view,
        )
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    out = a.run_dir.resolve()
    rec = Recorder(a.config.resolve(), out, "part2_evaluate")
    rec.state.update(
        type="part2_formal_evaluation",
        scene=cfg["scene"],
        variant=cfg["variant"],
        training_run=cfg["training_run"],
        stage="input_validation",
        processed_views=0,
    )
    shutil.copy2(__file__, out / "evaluate_part2_i3dgs.py.snapshot")
    rec.flush()
    try:
        with rec.stage("input_and_pose_validation"):
            train = ROOT / cfg["training_run"]
            state = json.loads((train / "run.json").read_text())
            assert state["status"] == "completed"
            meta = json.loads((train / "model/metadata.json").read_text())
            opts = json.loads((train / "resolved_options.json").read_text())
            split = json.loads((ROOT / cfg["split"]).read_text())
            inputs = json.loads((train / "input_manifest.json").read_text())
            names = sorted(k["info"]["name"] for k in meta["keyframes"])
            assert names and set(names) <= set(r["name"] for r in inputs)
            assert not set(names) & set(split["test_images"]) and all(
                "colour_corr" in k for k in meta["keyframes"]
            )
            refs = {
                c["image_name"]: c
                for c in json.loads((ROOT / cfg["reference_cameras"]).read_text())
            }
            keys = {k["info"]["name"]: k for k in meta["keyframes"]}
            estimated = {n: np.linalg.inv(np.array(keys[n]["Rt"])) for n in names}
            centers = np.array([estimated[n][:3, 3] for n in names])
            target = np.array([refs[n]["cam_trans"] for n in names])
            scale, rotation, translation = fit_sim3(centers, target)
            aligned = scale * centers @ rotation.T + translation
            error = np.linalg.norm(aligned - target, axis=1)
            estR = rotation @ np.array([estimated[n][:3, :3] for n in names])
            gtR = Rotation.from_quat([refs[n]["cam_quat"] for n in names]).as_matrix()
            degrees = np.degrees(
                np.arccos(
                    np.clip(
                        (
                            np.trace(
                                np.swapaxes(estR, -1, -2) @ gtR, axis1=-2, axis2=-1
                            )
                            - 1
                        )
                        / 2,
                        -1,
                        1,
                    )
                )
            )
            alignment = dict(
                direction="reconstruction_to_reference",
                scale=scale,
                rotation=rotation.tolist(),
                translation=translation.tolist(),
                fit_images=names,
                test_used_for_fit=False,
            )
            save(out / "alignment.json", alignment)
            pose = dict(
                ATE_RMSE_reference_units=float(np.sqrt(np.mean(error**2))),
                mean_rotation_error_degrees=float(degrees.mean()),
                input_images=len(inputs),
                registered_keyframes=len(names),
                registered_keyframe_coverage=len(names) / len(inputs),
                evaluated_frames="Registered training keyframes only; keyframe coverage is not a localization success rate",
                reference_units="not verified meters",
                frame_selection_stats=state["allocator_result"].get(
                    "frame_selection_stats"
                ),
                unresolved_shelf=state["allocator_result"].get("unresolved_shelf", []),
            )
            save(out / "pose_summary.json", pose)
            save(
                out / "per_camera.json",
                [
                    dict(
                        image_name=n,
                        position_error_reference_units=float(error[i]),
                        rotation_error_degrees=float(degrees[i]),
                        aligned_center=aligned[i].tolist(),
                        reference_center=target[i].tolist(),
                    )
                    for i, n in enumerate(names)
                ],
            )
            hashes = {
                str(f): sha(f)
                for f in [
                    train / "model/hierarchy.ply",
                    train / "model/metadata.json",
                    train / "resolved_options.json",
                    ROOT / cfg["reference_cameras"],
                    ROOT / cfg["split"],
                ]
            }
            hashes.update(
                {
                    str(training_image_path(ROOT, cfg, n)): r["sha256"]
                    for r in inputs
                    for n in [r["name"]]
                }
            )
            save(out / "input_manifest.json", hashes)
            check = self_check()
            K = np.array([[201.0, 0, 127.2], [0, 203.0, 126.8], [0, 0, 1.0]])
            xyz = np.array([[0.1, 0.2, 1.0, 1.0], [-0.3, 0.1, 2.0, 1.0]])
            clip = xyz @ projection(K, 256, 256).T
            pixels = (clip[:, :2] / clip[:, 3:4] + 1) * 128 - 0.5
            expected = xyz[:, :2] / xyz[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]
            np.testing.assert_allclose(pixels, expected, atol=1e-10)
        with rec.stage("renderer_model_loading", gpu=True):
            model = SceneModel.from_scene(
                str(train / "model"), argparse.Namespace(**opts)
            )
            for k in model.keyframes:
                assert np.allclose(
                    k.colour_corr.detach().cpu(), keys[k.info["name"]]["colour_corr"]
                )
        with rec.stage("metric_model_loading", gpu=True):
            image_utils = gs_module(
                "p2_fixed_gs_image_utils", GS / "utils/image_utils.py"
            )
            loss_utils = gs_module("p2_fixed_gs_loss_utils", GS / "utils/loss_utils.py")
            sys.path.append(str(GS))
            from lpipsPyTorch.modules.lpips import LPIPS

            metric = LPIPS(net_type="vgg", version="0.1").cuda().eval()
            rec.state["metric_source_sha256"] = {
                str(p): sha(p)
                for p in [
                    GS / "utils/image_utils.py",
                    GS / "utils/loss_utils.py",
                    GS / "lpipsPyTorch/modules/lpips.py",
                ]
            }
            cache = Path(torch.hub.get_dir()) / "checkpoints"
            rec.state["metric_weights_sha256"] = {
                p.name: sha(p) for p in cache.glob("*vgg*")
            }
        source_order = sorted(split["train_images"] + split["test_images"])
        order = {n: i for i, n in enumerate(source_order)}
        rows_by_set = {}
        exposures = []
        for group, viewnames in [("train", names), ("test", split["test_images"])]:
            (out / group / "renders").mkdir(parents=True)
            (out / group / "gt").mkdir()
            rows = []
            for index, name in enumerate(viewnames):
                rec.state.update(
                    stage=group + "_evaluation",
                    processed_views=index,
                    total_views=len(viewnames),
                )
                rec.flush()
                with rec.stage(group + "_image_and_camera_preparation", gpu=True):
                    if group == "train":
                        camera = estimated[name]
                        w2c = np.linalg.inv(camera)
                        f = keys[name]["f"]
                        w, h = cfg["image_size_wh"]
                        K = np.array(
                            [[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]]
                        )
                        neighbours = [name]
                        corr = np.array(keys[name]["colour_corr"])
                    else:
                        c = refs[name]
                        w, h = cfg["image_size_wh"]
                        K = np.array(
                            [
                                [c["fx"] * w, 0, c["cx"] * w],
                                [0, c["fy"] * h, c["cy"] * h],
                                [0, 0, 1.0],
                            ]
                        )
                        c2w = np.eye(4)
                        c2w[:3, :3] = (
                            rotation.T @ Rotation.from_quat(c["cam_quat"]).as_matrix()
                        )
                        c2w[:3, 3] = (
                            rotation.T
                            @ (np.array(c["cam_trans"]) - translation)
                            / scale
                        )
                        w2c = np.linalg.inv(c2w)
                        before = [n for n in names if order[n] < order[name]]
                        after = [n for n in names if order[n] > order[name]]
                        neighbours = (
                            [max(before, key=order.get)] if before else []
                        ) + ([min(after, key=order.get)] if after else [])
                        assert neighbours
                        corr = np.mean(
                            [np.array(keys[n]["colour_corr"]) for n in neighbours],
                            axis=0,
                        )
                        exposures.append(
                            dict(
                                image_name=name,
                                training_neighbours=neighbours,
                                colour_corr=corr.tolist(),
                                K=K.tolist(),
                                world_to_camera=w2c.tolist(),
                            )
                        )
                    imagepath = (
                        training_image_path(ROOT, cfg, name)
                        if group == "train"
                        else test_image_path(ROOT, cfg, name)
                    )
                    original = Image.open(imagepath).convert("RGB")
                    assert original.size == (w, h)
                    target_tensor = (
                        torch.from_numpy(np.array(original).copy())
                        .permute(2, 0, 1)
                        .contiguous()
                        .float()
                        .cuda()[None]
                        / 255
                    )
                with rec.stage(
                    group + "_rendering_and_fixed_colour_correction", gpu=True
                ):
                    if group == "test" and "distortion_opencv" in refs[name]:
                        from reference_camera import sensor_grid

                        grid, vw, vh, roundtrip = sensor_grid(
                            K, refs[name]["distortion_opencv"], w, h
                        )
                        virtual = K.copy()
                        virtual[:2, 2] = [(vw - 1) / 2, (vh - 1) / 2]
                        canvas = render_reference(model, virtual, vw, vh, w2c)
                        prediction = F.grid_sample(
                            canvas[None],
                            torch.from_numpy(grid)[None].to("cuda"),
                            mode="bilinear",
                            padding_mode="zeros",
                            align_corners=True,
                        )[0]
                        exposures[-1].update(
                            distortion_opencv=refs[name]["distortion_opencv"],
                            sensor_roundtrip_error_px=roundtrip,
                        )
                    else:
                        prediction = render_reference(model, K, w, h, w2c)
                    if group == "train" and index == 0:
                        # Validate the external adapter against the official renderer at an estimated camera.
                        with torch.no_grad():
                            official = model.render(
                                w,
                                h,
                                torch.tensor(
                                    w2c, dtype=torch.float32, device="cuda"
                                ).T.contiguous(),
                                1.0,
                            )["render"]
                        max_adapter_difference = float(
                            (official - prediction).abs().max()
                        )
                        assert max_adapter_difference < 2e-5, max_adapter_difference
                    correction = torch.tensor(
                        corr, dtype=prediction.dtype, device="cuda"
                    )
                    prediction = (
                        (correction[:, :3] @ prediction.flatten(1) + correction[:, 3:4])
                        .reshape(3, h, w)
                        .clamp(0, 1)
                    )
                    assert torch.isfinite(prediction).all()
                with rec.stage(group + "_loss_and_png_output", gpu=True):
                    with torch.no_grad():
                        l1 = float((prediction[None] - target_tensor).abs().mean())
                        ss = float(loss_utils.ssim(prediction[None], target_tensor))
                        quant = (
                            prediction.mul(255).add(0.5).clamp(0, 255).to(torch.uint8)
                        )
                        Image.fromarray(quant.permute(1, 2, 0).cpu().numpy()).save(
                            out / group / "renders" / name
                        )
                        original.save(out / group / "gt" / name)
                with rec.stage(group + "_quality_metrics", gpu=True):
                    with torch.no_grad():
                        pred = quant.contiguous().float()[None] / 255
                        rows.append(
                            dict(
                                image_name=name,
                                loss=0.85 * l1 + 0.15 * (1 - ss),
                                L1=l1,
                                unquantized_SSIM=ss,
                                PSNR=float(
                                    image_utils.psnr(pred, target_tensor).mean()
                                ),
                                SSIM=float(loss_utils.ssim(pred, target_tensor)),
                                LPIPS=float(metric(pred, target_tensor).mean()),
                            )
                        )
            save(out / group / "per_view.json", rows)
            means = {
                k: float(np.mean([v[k] for v in rows]))
                for k in ["loss", "L1", "unquantized_SSIM", "PSNR", "SSIM", "LPIPS"]
            }
            assert all(np.isfinite(list(means.values())))
            means["image_count"] = len(rows)
            rows_by_set[group] = means
            save(out / group / "summary.json", means)
        with rec.stage("final_validation_and_export"):
            assert all(sha(Path(f)) == digest for f, digest in hashes.items())
            save(out / "test_exposure_and_cameras.json", exposures)
            save(
                out / "summary.json",
                dict(
                    scene=cfg["scene"],
                    variant=cfg["variant"],
                    pose=pose,
                    **rows_by_set,
                    train_loss_scope="registered training keyframes only",
                    loss_formula=".85*L1+.15*(1-SSIM), raw RGB",
                    quality_inputs="PNG-equivalent uint8 RGB; official P1 metrics",
                    test_rgb_used_for_pose_or_colour_fit=False,
                    model_load_mode="Official hierarchy loader, synchronous test cut tau=1",
                ),
            )
            save(
                out / "validation.json",
                dict(
                    passed=True,
                    sim3_self_check=check,
                    pixel_projection_self_check=True,
                    official_render_adapter_max_difference=max_adapter_difference,
                    colour_parameters_restored=True,
                    source_hashes_unchanged=True,
                    full_fixed_test_count=len(split["test_images"]),
                    test_excluded_from_pose_fit=True,
                ),
            )
            (out / "README.md").write_text(
                f"# Part 2 独立评价：{cfg['scene']} / {cfg['variant']}\n\n位姿与测试渲染评价完成。注册训练关键帧 {len(names)}，固定测试照片 {len(split['test_images'])}。数值见 summary.json，逐相机误差 per_camera.json，训练/测试逐图指标及渲染在 train/、test/。参考相机与曝光传播见 test_exposure_and_cameras.json；无测试图像拟合或测试位姿优化。\n"
            )
        rec.state.update(stage="completed", processed_views=len(split["test_images"]))
        rec.finish("completed")
    except BaseException:
        rec.finish("failed_or_interrupted", traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
