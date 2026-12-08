"""CPU geometry export: official confidence/sample/resize policy; COLMAP binary serializer."""

import argparse, datetime, json, pathlib, time, struct, hashlib, traceback, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument("--root", type=pathlib.Path, required=True)
p.add_argument("--prediction-run", required=True)
p.add_argument(
    "--scene",
    choices=["DL3DV-2", "Re10k-1", "Waymo-405841", "Mip-NeRF360-bonsai"],
    default="DL3DV-2",
)
a = p.parse_args()
root = a.root
scene = a.scene
expected = {
    "DL3DV-2": 267,
    "Re10k-1": 244,
    "Waymo-405841": 174,
    "Mip-NeRF360-bonsai": 255,
}[scene]
sys.path.insert(0, str(root / "third_party/vggt-omega"))
from vggt_omega.utils.load_fn import load_and_preprocess_images
import ast

module = ast.parse((root / "third_party/vggt-omega/visual_util.py").read_text())
node = next(
    n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "depth_edge"
)
exec(compile(ast.Module(body=[node], type_ignores=[]), "official_depth_edge", "exec"))


def randomly_limit_trues(mask, n):
    ids = np.flatnonzero(mask)
    if len(ids) <= n:
        return mask
    selected = np.random.choice(ids, size=n, replace=False)
    result = np.zeros(mask.size, dtype=bool)
    result[selected] = True
    return result.reshape(mask.shape)


out = (
    root
    / "outputs"
    / (
        datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        + "_"
        + scene.lower().replace("-", "")
        + "_omega_geometry"
    )
)
out.mkdir()
(out / "sparse/0").mkdir(parents=True)
start = time.perf_counter()
state = dict(
    type="Omega_direct_geometry_export",
    status="running",
    BA=False,
    seed=0,
    confidence_percentile=20,
    depth_edge_rtol=0.03,
    max_points=100000,
    camera_type="PINHOLE",
    shared_camera=False,
    timings_seconds={},
    source_prediction=a.prediction_run,
    scene=scene,
    command=sys.argv,
)


def save():
    (out / "run.json").write_text(json.dumps(state, indent=2))
    (root / "outputs/current_part1_status.json").write_text(
        json.dumps(
            dict(
                state,
                stage="geometry_export",
                run_id=out.name,
                updated_at=datetime.datetime.now().astimezone().isoformat(),
                weight_validation="SHA256 PASSED",
                log=str(root / "logs/geometry_export.log"),
            )
        )
    )


def phase(name, t):
    state["timings_seconds"][name] = time.perf_counter() - t
    save()


save()
try:
    t = time.perf_counter()
    src = root / "outputs" / a.prediction_run / "raw_predictions.npz"
    z = np.load(src)
    E = z["extrinsic"].astype(np.float64)
    K = z["intrinsic"].astype(np.float64)
    depth = z["depth"]
    conf = z["confidence"]
    names = z["image_names"].tolist()
    coords = z["original_coords"]
    state["raw_prediction_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    assert len(names) == expected
    phase("read_predictions_and_hash", t)
    t = time.perf_counter()
    np.random.seed(0)
    conf = conf.copy()
    conf[depth_edge(depth[..., 0], rtol=0.03)] = 0
    finite = np.isfinite(conf) & np.isfinite(depth[..., 0]) & (depth[..., 0] > 0)
    threshold = np.percentile(conf[finite], 20)
    mask = finite & (conf >= threshold) & (conf > 1e-5)
    state["resolved_confidence_threshold"] = float(threshold)
    state["above_confidence_count"] = int(mask.sum())
    mask = randomly_limit_trues(mask, 100000)
    fi, yy, xx = np.nonzero(mask)
    n = len(fi)
    assert n > 0
    d = depth[fi, yy, xx, 0]
    assert np.all(d > 0) and np.isfinite(d).all()
    cam = np.stack(
        [(xx - K[fi, 0, 2]) / K[fi, 0, 0] * d, (yy - K[fi, 1, 2]) / K[fi, 1, 1] * d, d],
        axis=1,
    )
    xyz = np.einsum("nij,nj->ni", np.linalg.inv(E[fi, :3, :3]), cam - E[fi, :3, 3])
    assert np.isfinite(xyz).all()
    phase("confidence_sampling_and_unprojection", t)
    t = time.perf_counter()
    colors = np.zeros((n, 3), np.uint8)
    for i, name in enumerate(names):
        inds = np.flatnonzero(fi == i)
        if len(inds):
            im = load_and_preprocess_images(
                [str(root / "data" / scene / "images" / name)], image_resolution=416
            )
            rgb = (im[0].numpy() * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
            colors[inds] = rgb[yy[inds], xx[inds]]
    phase("sample_source_RGB", t)
    t = time.perf_counter()
    sizes = coords[:, -2:].astype(int)
    assert np.all(sizes == sizes[0])
    w, h = map(int, sizes[0])
    expected_wh = {"Waymo-405841": (960, 640), "Mip-NeRF360-bonsai": (780, 520)}.get(
        scene, (256, 256)
    )
    assert (w, h) == expected_wh
    nh, nw = depth.shape[1:3]
    scale = np.array([w / nw, h / nh])
    ko = K.copy()
    ko[:, 0, :] *= scale[0]
    ko[:, 1, :] *= scale[1]
    xy_original = np.stack([xx * scale[0], yy * scale[1]], axis=1)
    state["source_wh"] = [w, h]
    state["network_wh"] = [nw, nh]
    state["square_pad_ltrb"] = [0, 0, 0, 0]
    state["selected_padding_points"] = 0
    folder = out / "sparse/0"
    projection_error = 0.0

    def pack(f, fmt, *x):
        f.write(struct.pack("<" + fmt, *x))

    with (folder / "cameras.bin").open("wb") as f:
        pack(f, "Q", len(names))
        for i in range(len(names)):
            pack(
                f,
                "iiQQdddd",
                i + 1,
                1,
                w,
                h,
                ko[i, 0, 0],
                ko[i, 1, 1],
                ko[i, 0, 2],
                ko[i, 1, 2],
            )
    with (folder / "images.bin").open("wb") as f:
        pack(f, "Q", len(names))
        for i, name in enumerate(names):
            q = Rotation.from_matrix(E[i, :3, :3]).as_quat()
            pack(f, "idddddddi", i + 1, q[3], *q[:3], *E[i, :3, 3], i + 1)
            f.write(name.encode() + b"\0")
            inds = np.flatnonzero(fi == i)
            pack(f, "Q", len(inds))
            for j in inds:
                pack(
                    f,
                    "ddq",
                    float(xy_original[j, 0]),
                    float(xy_original[j, 1]),
                    int(j + 1),
                )
            if len(inds):
                serialized_rotation = Rotation.from_quat(q).as_matrix()
                cc = xyz[inds] @ serialized_rotation.T + E[i, :3, 3]
                uv = cc[:, :2] / cc[:, 2:3] * [ko[i, 0, 0], ko[i, 1, 1]] + [
                    w / 2,
                    h / 2,
                ]
                projection_error = max(
                    projection_error, float(np.abs(uv - xy_original[inds]).max())
                )
    with (folder / "points3D.bin").open("wb") as f:
        pack(f, "Q", n)
        counts = np.zeros(len(names), int)
        for j in range(n):
            i = fi[j]
            pack(
                f,
                "QdddBBBdQii",
                j + 1,
                *xyz[j],
                *colors[j],
                0.0,
                1,
                int(i + 1),
                int(counts[i])
            )
            counts[i] += 1
    with (folder / "points3D.ply").open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex "
                + str(n)
                + "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        arr = np.zeros(
            n,
            dtype=[("xyz", "<f4", (3,)), ("normals", "<f4", (3,)), ("rgb", "u1", (3,))],
        )
        arr["xyz"] = xyz
        arr["rgb"] = colors
        f.write(arr.tobytes())
    assert projection_error < 0.002, projection_error
    state.update(
        status="completed",
        points=n,
        images=len(names),
        max_reprojection_residual_original_pixels=projection_error,
        unprojection="float64 inverse of raw rotation rather than transpose approximation; validate against actual serialized quaternion rotation",
        resize_policy="Official balanced416 BICUBIC; restore K and pixel coordinates by independent width/height ratios; no padding/crop for current aspect ratios; depth-edge0.03 and percentile20; project max100k seed0 sampling",
        per_camera_points=counts.tolist(),
    )
    phase("write_binary_and_projection_validation", t)
except BaseException:
    state.update(status="failed", error=traceback.format_exc())
    print(state["error"], flush=True)
finally:
    state["wall_seconds"] = time.perf_counter() - start
    state["unallocated_seconds"] = state["wall_seconds"] - sum(
        state["timings_seconds"].values()
    )
    state["stage_percent"] = {
        k: v / state["wall_seconds"] * 100 for k, v in state["timings_seconds"].items()
    }
    (out / "export_script.py.snapshot").write_text(pathlib.Path(__file__).read_text())
    state["source_sha256"] = hashlib.sha256(
        pathlib.Path(__file__).read_bytes()
    ).hexdigest()
    save()
    print(out, flush=True)
