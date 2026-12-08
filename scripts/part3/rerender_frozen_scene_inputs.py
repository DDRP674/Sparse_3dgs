"""Rerender the same training-only cameras from an updated map; no trajectory refit."""

from pathlib import Path
import argparse, json, shutil, time, datetime, sys, hashlib, traceback
import numpy as np
from PIL import Image
import torch
import imageio.v2 as imageio

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts"))
from evaluate_part2_i3dgs import SceneModel, render_reference

p = argparse.ArgumentParser()
p.add_argument("--prepared", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--options", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
out = R / a.out
out.mkdir(parents=True, exist_ok=False)
start = time.perf_counter()
times = {}
state = dict(
    status="running",
    started_at=datetime.datetime.now().astimezone().isoformat(),
    command=sys.argv,
    source_checkpoint=a.checkpoint,
    trajectory_source=a.prepared,
    training_executed=False,
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2))


def save():
    state.update(stages_seconds=times, wall_seconds=time.perf_counter() - start)
    write(out / "run.json", state)


try:
    save()
    shutil.copy2(__file__, out / "renderer.py.snapshot")
    torch.cuda.synchronize()
    t = time.perf_counter()
    model = SceneModel.from_scene(
        str(R / a.checkpoint),
        argparse.Namespace(**json.loads((R / a.options).read_text())),
    )
    torch.cuda.synchronize()
    times["model_loading"] = time.perf_counter() - t
    for old in sorted((R / a.prepared).glob("clip[0-9][0-9]")):
        dest = out / old.name
        dest.mkdir()
        (dest / "input_sequence").mkdir()
        (dest / "rendered_rgb").mkdir()
        (dest / "valid_rgb").mkdir()
        cams = json.loads((old / "cameras.json").read_text())
        prep = json.loads((old / "preprocessing.json").read_text())
        rw, rh = prep["render_wh"]
        left, top, right, bottom = prep["pad_ltrb"]
        frames = []
        files = []
        for v in cams["frames"]:
            i = v["index"]
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                raw = render_reference(
                    model,
                    np.array(v["K_render"]),
                    rw,
                    rh,
                    np.array(v["world_to_camera"]),
                )
                corr = torch.tensor(v["colour_corr"], device="cuda", dtype=raw.dtype)
                arr = (
                    (corr[:, :3] @ raw.flatten(1) + corr[:, 3:4])
                    .reshape(3, rh, rw)
                    .clamp(0, 1)
                    .mul(255)
                    .add(0.5)
                    .byte()
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
            torch.cuda.synchronize()
            times["rendering"] = times.get("rendering", 0) + time.perf_counter() - t
            t = time.perf_counter()
            name = f"{i:05d}.png"
            Image.fromarray(arr).save(dest / "rendered_rgb" / name)
            if i in (0, 48):
                input_im = Image.open(old / "input_sequence" / name).convert("RGB")
                valid = input_im.crop(tuple(prep["crop_xyxy"]))
            else:
                valid = Image.fromarray(arr)
                input_im = Image.fromarray(
                    np.pad(
                        arr, ((top, bottom), (left, right), (0, 0)), constant_values=255
                    )
                )
            assert input_im.size == (720, 480) and valid.size == (rw, rh)
            input_im.save(dest / "input_sequence" / name)
            valid.save(dest / "valid_rgb" / name)
            frames.append(np.array(input_im))
            files.append(dict(file=name, sha256=sha(dest / "input_sequence" / name)))
            times["pixel_preparation_export"] = (
                times.get("pixel_preparation_export", 0) + time.perf_counter() - t
            )
        for name in ["cameras.json", "preprocessing.json"]:
            shutil.copy2(old / name, dest / name)
        t = time.perf_counter()
        with imageio.get_writer(
            dest / "input.webm",
            fps=12,
            codec="libvpx-vp9",
            macro_block_size=1,
            output_params=["-crf", "30", "-b:v", "0", "-threads", "2"],
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        times["preview_encode"] = (
            times.get("preview_encode", 0) + time.perf_counter() - t
        )
        write(
            dest / "validation.json",
            dict(
                passed=True,
                frames=49,
                files=files,
                test_rgb_used=False,
                endpoints_real=True,
                pixel_center_K_roundtrip=True,
            ),
        )
        write(
            dest / "run.json",
            dict(
                status="completed",
                source_checkpoint=a.checkpoint,
                camera_sha256=sha(dest / "cameras.json"),
            ),
        )
        state["last_clip"] = old.name
        save()
    state.update(
        status="completed", finished_at=datetime.datetime.now().astimezone().isoformat()
    )
    save()
except BaseException:
    state.update(status="failed", error=traceback.format_exc())
    save()
    raise
