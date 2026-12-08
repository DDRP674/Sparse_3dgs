"""Read-only scene-specific native rendering, reversible size/K preparation, all7 previews."""

from pathlib import Path
import argparse, json, datetime, time, hashlib, sys, shutil, traceback
from contextlib import contextmanager
import numpy as np
from PIL import Image
import torch
import imageio.v2 as imageio
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_part2_i3dgs import SceneModel, render_reference

p = argparse.ArgumentParser()
p.add_argument("--config", required=True, type=Path)
p.add_argument("--plan-run", required=True, type=Path)
a = p.parse_args()
cfg = json.loads(a.config.read_text())
planroot = ROOT / a.plan_run
plan = json.loads((planroot / "sampling_plan.json").read_text())
assert plan["config"]["scene"] == cfg["scene"]
start = time.perf_counter()
stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
out = (
    ROOT
    / cfg.get("output_parent", "outputs/runs")
    / (stamp + "_part3_" + cfg["scene"] + "_linear_prepared_inputs")
)
out.mkdir(parents=True)
times = {}
state = dict(
    run_id=out.name,
    status="running",
    scene=cfg["scene"],
    started_at=datetime.datetime.now().astimezone().isoformat(),
    command=sys.argv,
    generative_inference=False,
    training_executed=False,
    map_updates=False,
    completed=[],
)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2))


def save():
    state.update(wall_seconds=time.perf_counter() - start, stages_seconds=times.copy())
    write(out / "run.json", state)


@contextmanager
def stage(name, gpu=False):
    if gpu:
        torch.cuda.synchronize()
    t = time.perf_counter()
    try:
        yield
    finally:
        if gpu:
            torch.cuda.synchronize()
        times[name] = times.get(name, 0) + time.perf_counter() - t


try:
    shutil.copy2(__file__, out / "renderer.py.snapshot")
    shutil.copy2(a.config, out / "config.json")
    shutil.copy2(planroot / "trajectory.png", out / "trajectory.png")
    base = ROOT / cfg["training_run"]
    mp = base / cfg["checkpoint"]
    model_hash = sha(mp / "hierarchy.ply")
    meta_hash = sha(mp / "metadata.json")
    meta = read(mp / "metadata.json")
    keys = sorted(meta["keyframes"], key=lambda k: k["info"]["name"])
    W, H = cfg["image_size_wh"]
    rw, rh = cfg["native_render_wh"]
    left, top, right, bottom = cfg["pad_ltrb"]
    assert (
        rw + left + right == 720
        and rh + top + bottom == 480
        and np.isclose(rw / W, rh / H)
    )
    S = np.array(
        [[rw / W, 0, (rw / W - 1) / 2], [0, rh / H, (rh / H - 1) / 2], [0, 0, 1.0]]
    )
    P = np.array([[1, 0, left], [0, 1, top], [0, 0, 1.0]])
    K = np.array(
        [[keys[0]["f"], 0, (W - 1) / 2], [0, keys[0]["f"], (H - 1) / 2], [0, 0, 1.0]]
    )
    KR = S @ K
    KN = P @ KR
    np.testing.assert_allclose(np.linalg.inv(S) @ np.linalg.inv(P) @ KN, K, atol=1e-9)
    ev = ROOT / cfg["evaluation"]
    real = []
    tests = []
    for k in keys:
        n = k["info"]["name"]
        f = ROOT / cfg["prepared_scene"] / "init_train/images" / n
        assert Image.open(f).size == (W, H)
        real.append(
            dict(
                name=n,
                image=str(f.relative_to(ROOT)),
                sha256=sha(f),
                K=[[k["f"], 0, (W - 1) / 2], [0, k["f"], (H - 1) / 2], [0, 0, 1]],
                world_to_camera=k["Rt"],
                colour_corr=k["colour_corr"],
            )
        )
    for v in read(ev / "test_exposure_and_cameras.json"):
        f = ROOT / cfg["prepared_scene"] / "gs_test/images" / v["image_name"]
        assert Image.open(f).size == (W, H)
        tests.append(
            dict(v, name=v["image_name"], image=str(f.relative_to(ROOT)), sha256=sha(f))
        )
    assert not {x["name"] for x in real} & {x["name"] for x in tests}
    write(
        out / "camera_and_size_manifest.json",
        dict(
            scene=cfg["scene"],
            baseline=str(mp.relative_to(ROOT)),
            clip_count=len(plan["clips"]),
            trajectory_method="adjacent linear + quaternion SLERP",
            raw_source_wh=cfg["source_size_wh"],
            image_wh=[W, H],
            render_wh=[rw, rh],
            network_wh=[720, 480],
            pad_ltrb=cfg["pad_ltrb"],
            pad_rgb=[255] * 3,
            K_source=K.tolist(),
            K_render=KR.tolist(),
            K_model=KN.tolist(),
            original_to_render=S.tolist(),
            render_to_model=P.tolist(),
            model_back_to_original=(np.linalg.inv(S) @ np.linalg.inv(P)).tolist(),
            real=real,
            test=tests,
            test_alignment=str((ev / "alignment.json").relative_to(ROOT)),
            test_policy="Only inherited monitoring cameras; no test RGB used for rendering reference/trajectory construction",
            generation_status="not started",
        ),
    )
    state.update(
        environment=dict(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
        ),
        source_model_sha256=model_hash,
        source_metadata_sha256=meta_hash,
    )
    save()
    with stage("load_scene", True):
        model = SceneModel.from_scene(
            str(mp), argparse.Namespace(**read(base / "resolved_options.json"))
        )
    for clip in plan["clips"]:
        ci = clip["index"] + 1
        dest = out / f"clip{ci:02d}"
        dest.mkdir()
        for folder in ["input_sequence", "rendered_rgb", "valid_rgb"]:
            (dest / folder).mkdir()
        ia, ib = clip["reference_indices"]
        na, nb = clip["reference_images"]
        assert [keys[x]["info"]["name"] for x in (ia, ib)] == [na, nb]
        refs = {
            n: np.array(
                Image.open(ROOT / cfg["prepared_scene"] / "init_train/images" / n)
                .convert("RGB")
                .resize((rw, rh), Image.Resampling.LANCZOS)
            )
            for n in [na, nb]
        }
        rows = []
        video = []
        hashes = []
        for i, pose in enumerate(clip["camera_to_world"]):
            w2c = np.linalg.inv(np.asarray(pose))
            alpha = i / 48
            corr = (1 - alpha) * np.array(keys[ia]["colour_corr"]) + alpha * np.array(
                keys[ib]["colour_corr"]
            )
            with stage("render_native", True), torch.no_grad():
                raw = render_reference(model, KR, rw, rh, w2c)
                c = torch.tensor(corr, device="cuda", dtype=raw.dtype)
                pred = (
                    (c[:, :3] @ raw.flatten(1) + c[:, 3:4])
                    .reshape(3, rh, rw)
                    .clamp(0, 1)
                )
                assert torch.isfinite(pred).all()
                arr = (
                    pred.mul(255)
                    .add(0.5)
                    .to(torch.uint8)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
            with stage("prepare_and_validate_pixels"):
                valid = refs[na] if i == 0 else refs[nb] if i == 48 else arr
                pad = np.pad(
                    valid,
                    ((top, bottom), (left, right), (0, 0)),
                    mode="constant",
                    constant_values=255,
                )
                assert pad.shape == (480, 720, 3)
                assert np.array_equal(pad[top : top + rh, left : left + rw], valid)
                name = f"{i:05d}.png"
                Image.fromarray(pad).save(dest / "input_sequence" / name)
                Image.fromarray(valid).save(dest / "valid_rgb" / name)
                Image.fromarray(arr).save(dest / "rendered_rgb" / name)
                video.append(pad)
                hashes.append(
                    dict(file=name, sha256=sha(dest / "input_sequence" / name))
                )
                rows.append(
                    dict(
                        index=i,
                        image=name,
                        camera_to_world=pose,
                        world_to_camera=w2c.tolist(),
                        K_render=KR.tolist(),
                        K_padded=KN.tolist(),
                        colour_corr=corr.tolist(),
                        training_K=K.tolist(),
                        real_reference=na if i == 0 else nb if i == 48 else None,
                    )
                )
        with stage("encode_previews"):
            with imageio.get_writer(
                dest / "input.webm",
                fps=12,
                codec="libvpx-vp9",
                macro_block_size=1,
                output_params=["-crf", "30", "-b:v", "0", "-threads", "2"],
            ) as writer:
                for frame in video:
                    writer.append_data(frame)
            reader = imageio.get_reader(dest / "input.webm")
            assert reader.count_frames() == 49
            reader.close()
            # Contact sheet uses unchanged input ratios, only display-resized.
            thumb = Image.new("RGB", (720, 320), "white")
            for j, i in enumerate([0, 8, 16, 24, 36, 48]):
                thumb.paste(
                    Image.fromarray(video[i]).resize(
                        (240, 160), Image.Resampling.LANCZOS
                    ),
                    ((j % 3) * 240, (j // 3) * 160),
                )
            thumb.save(dest / "storyboard.jpg")
        write(dest / "cameras.json", dict(frames=rows, reference_images=[na, nb]))
        write(
            dest / "preprocessing.json",
            dict(
                source_wh=[W, H],
                render_wh=[rw, rh],
                input_wh=[720, 480],
                pad_ltrb=cfg["pad_ltrb"],
                crop_xyxy=[left, top, left + rw, top + rh],
                K_source=K.tolist(),
                K_render=KR.tolist(),
                K_padded=KN.tolist(),
                padding_mode="constant white" if left or right else "none",
                pixel_transform=(P @ S).tolist(),
                resampling="Pillow LANCZOS for real reference; scene rendered natively at valid size",
                back_to_training="remove padding then LANCZOS to original training dimensions; pixel-center affine inverse restores K",
            ),
        )
        write(
            dest / "validation.json",
            dict(
                passed=True,
                frames=49,
                files=hashes,
                pixel_center_K_roundtrip=True,
                central_pixels_exact=True,
                endpoints_real=True,
                test_rgb_used=False,
            ),
        )
        write(
            dest / "run.json",
            dict(
                run_id=out.name + f"_clip{ci:02d}",
                status="completed",
                input_preparation_only=True,
                source_model_sha256=model_hash,
            ),
        )
        state["completed"].append(ci)
        save()
        print(cfg["scene"], "clip", ci, "prepared", flush=True)
    assert (
        sha(mp / "hierarchy.ply") == model_hash
        and sha(mp / "metadata.json") == meta_hash
    )
    sections = "".join(
        f'<h2>第{i}段：两个训练参考之间的候选轨迹</h2><video controls muted loop preload="metadata"><source src="clip{i:02d}/input.webm" type="video/webm"></video><img src="clip{i:02d}/storyboard.jpg">'
        for i in range(1, len(plan["clips"]) + 1)
    )
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><style>body{background:#18222e;color:white;font:18px system-ui;max-width:1100px;margin:24px auto}video,img{max-width:100%}</style><h1>'
        + cfg["scene"]
        + '：轨迹与生成输入准备</h1><p>只准备输入，没有生成/训练。候选轨迹按原视频顺序连接相邻注册训练相机，位置直线插值、旋转SLERP，不绕圈；首尾为真实训练参考，其他帧为地图渲染。生成输入720×480，白边只用于方图，宽图保持比例无补边。采样数值有效不代表画面质量可靠，需检查空白、穿模和偏离观测区域。</p><img src="trajectory.png">'
        + sections
    )
    state.update(
        status="completed",
        finished_at=datetime.datetime.now().astimezone().isoformat(),
        stage_percent={
            k: v / (time.perf_counter() - start) * 100 for k, v in times.items()
        },
        unallocated_seconds=time.perf_counter() - start - sum(times.values()),
    )
    save()
    print(out, flush=True)
except BaseException:
    state.update(status="failed_or_interrupted", error=traceback.format_exc())
    save()
    raise
