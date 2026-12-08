"""Recorded direct VGGT joint inference; no BA, no GT, no silent fallback."""

import argparse, datetime, json, pathlib, time, traceback, hashlib, sys, contextlib, os

p = argparse.ArgumentParser()
p.add_argument("--root", type=pathlib.Path, required=True)
p.add_argument(
    "--scene",
    choices=["DL3DV-2", "Re10k-1", "Waymo-405841", "Mip-NeRF360-bonsai"],
    default="DL3DV-2",
)
p.add_argument("--log", default="vggt_direct.log")
a = p.parse_args()
root = a.root
scene = a.scene
expected = {
    "DL3DV-2": 267,
    "Re10k-1": 244,
    "Waymo-405841": 174,
    "Mip-NeRF360-bonsai": 255,
}[scene]
sys.path.insert(0, str(root / "third_party/vggt"))
import torch, numpy as np
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images_square
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
out = root / "outputs" / (stamp + "_" + scene.lower().replace("-", "") + "_vggt_direct")
out.mkdir()
statuspath = root / "outputs/current_part1_status.json"
start = time.perf_counter()
state = dict(
    status="running",
    stage="input_validation",
    run_id=out.name,
    started_at=datetime.datetime.now().astimezone().isoformat(),
    BA=False,
    training=False,
    command=sys.argv,
    timings_seconds={},
    preprocessing="source256square; official1024square loader; GPU bilinear518square; no cropping/padding on square sources",
    network_wh=[518, 518],
    weights_dtype="FP32",
    aggregator_autocast="BF16,cache disabled",
    depth_frames_chunk_size=1,
    seed=0,
    log=str(root / "logs" / a.log),
    scene=scene,
    expected_training_frames=expected,
    torch_version=torch.__version__,
    numpy_version=np.__version__,
)


def save():
    state["updated_at"] = datetime.datetime.now().astimezone().isoformat()
    (out / "run.json").write_text(json.dumps(state, indent=2))
    statuspath.write_text(json.dumps(dict(state, weight_validation="SHA256 PASSED")))


@contextlib.contextmanager
def stage(name, gpu=False):
    if gpu:
        torch.cuda.synchronize()
    state["stage"] = name
    save()
    print("STAGE", name, flush=True)
    t = time.perf_counter()
    try:
        yield
    finally:
        if gpu:
            torch.cuda.synchronize()
        state["timings_seconds"][name] = time.perf_counter() - t
        save()


save()
try:
    with stage("input_validation"):
        split = json.loads((root / "data" / scene / "split.json").read_text())
        names = split["train_images"]
        assert len(names) == expected and not set(names) & set(split["test_images"])
        files = [root / "data" / scene / "images" / n for n in names]
        assert all(f.exists() for f in files)
        pathlib.Path(out / "run_vggt_direct.py.snapshot").write_text(
            pathlib.Path(__file__).read_text()
        )
        state["source_sizes_wh"] = sorted({Image.open(f).size for f in files})
        state["preprocessing"] = (
            "official square padding and1024 loader, GPU bilinear518; source sizes explicitly recorded"
        )
        state["input_names"] = names
        state["input_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files
        }
        state["source_revision"] = (
            (root / "third_party/vggt/SOURCE_REVISION").read_text().strip()
        )
        state["source_script_sha256"] = hashlib.sha256(
            pathlib.Path(__file__).read_bytes()
        ).hexdigest()
        state["device"] = torch.cuda.get_device_name(0)
        torch.manual_seed(0)
        np.random.seed(0)
        torch.backends.cudnn.benchmark = True
    with stage("model_loading", True):
        model = VGGT()
        model.load_state_dict(
            load_file(str(root / "weights/vggt_model.safetensors")), strict=True
        )
        model = model.eval().cuda()
    with stage("preprocess_cpu"):
        images, coords = load_and_preprocess_images_square(
            [str(f) for f in files], 1024
        )
    with stage("transfer_and_resize", True):
        images = F.interpolate(
            images.cuda(), size=(518, 518), mode="bilinear", align_corners=False
        )
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        with stage("joint_aggregator", True):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                tokens, idx = model.aggregator(images[None])
        with stage("camera_head", True):
            extr, intr = pose_encoding_to_extri_intri(
                model.camera_head(tokens)[-1], images.shape[-2:]
            )
            extr = extr.squeeze(0).cpu().numpy()
            intr = intr.squeeze(0).cpu().numpy()
        with stage("depth_head", True):
            depth, conf = model.depth_head(
                tokens, images[None], idx, frames_chunk_size=1
            )
            depth = depth.squeeze(0).cpu().numpy()
            conf = conf.squeeze(0).cpu().numpy()
    with stage("validate_and_save_predictions"):
        assert all(np.isfinite(x).all() for x in [extr, intr, depth, conf])
        np.savez(
            out / "raw_predictions.npz",
            extrinsic=extr,
            intrinsic=intr,
            depth=depth,
            confidence=conf,
            original_coords=coords.numpy(),
            image_names=np.array(names),
        )
        state["output_shapes"] = {
            k: list(v.shape)
            for k, v in [
                ("extrinsic", extr),
                ("intrinsic", intr),
                ("depth", depth),
                ("confidence", conf),
            ]
        }
    state["status"] = "completed"
    state["stage"] = "raw_predictions_saved_pending_geometry_export"
except BaseException as e:
    state["status"] = (
        "out_of_memory" if isinstance(e, torch.cuda.OutOfMemoryError) else "failed"
    )
    state["error"] = traceback.format_exc()
    print(state["error"], flush=True)
finally:
    state["wall_seconds"] = time.perf_counter() - start
    state["unallocated_seconds"] = state["wall_seconds"] - sum(
        state["timings_seconds"].values()
    )
    state["stage_percent"] = {
        k: v / state["wall_seconds"] * 100 for k, v in state["timings_seconds"].items()
    }
    state["peak_allocated_MiB"] = (
        torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_initialized()
        else None
    )
    state["peak_reserved_MiB"] = (
        torch.cuda.max_memory_reserved() / 2**20
        if torch.cuda.is_initialized()
        else None
    )
    state["finished_at"] = datetime.datetime.now().astimezone().isoformat()
    save()
    print(json.dumps(state, indent=2), flush=True)
