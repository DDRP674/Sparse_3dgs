"""Deterministic camera-path planning with one weighted-coverage objective."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Iterable, Mapping, Sequence


Vec3 = tuple[float, float, float]
Mat4 = tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class Node:
    name: str
    layer: int
    row: int
    col: int
    center: Vec3
    world_to_camera: Mat4
    visible: frozenset[int]


@dataclass(frozen=True)
class PlanResult:
    nodes: tuple[Node, ...]
    score: float
    covered: frozenset[int]


@dataclass(frozen=True)
class Scene:
    points: tuple[Vec3, ...]
    keyframes: tuple[dict, ...]
    width: int
    height: int
    focal: float


_PLY_FORMATS = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


def parse_binary_ply_xyz(path: Path) -> list[Vec3]:
    """Read x/y/z from a binary little-endian scalar-property vertex PLY."""
    with Path(path).open("rb") as stream:
        lines = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PLY header has no end_header")
            text = line.decode("ascii").strip()
            lines.append(text)
            if text == "end_header":
                break
        if "format binary_little_endian 1.0" not in lines:
            raise ValueError("Only binary_little_endian PLY is supported")
        count = None
        properties: list[tuple[str, str]] = []
        active = None
        for line in lines:
            fields = line.split()
            if fields[:2] == ["element", "vertex"]:
                count = int(fields[2])
                active = "vertex"
            elif fields[:1] == ["element"]:
                active = fields[1]
            elif active == "vertex" and fields[:1] == ["property"]:
                if len(fields) != 3 or fields[1] not in _PLY_FORMATS:
                    raise ValueError("List or unknown vertex property is unsupported")
                properties.append((fields[2], fields[1]))
        if count is None or not {"x", "y", "z"}.issubset(n for n, _ in properties):
            raise ValueError("PLY vertex x/y/z properties are required")
        fmt = "<" + "".join(_PLY_FORMATS[t] for _, t in properties)
        size = struct.calcsize(fmt)
        index = {name: i for i, (name, _) in enumerate(properties)}
        result = []
        for _ in range(count):
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("Truncated PLY vertex data")
            row = struct.unpack(fmt, raw)
            result.append(
                (float(row[index["x"]]), float(row[index["y"]]), float(row[index["z"]]))
            )
        return result


def _score(ids: Iterable[int], weights: Mapping[int, float]) -> float:
    return math.fsum(weights.get(i, 0.0) for i in ids)


def _neighbors(a: Node, b: Node) -> bool:
    return (
        b.layer == a.layer + 1 and abs(a.row - b.row) <= 1 and abs(a.col - b.col) <= 1
    )


def plan_linear(
    layers: Sequence[Sequence[Node]], weights: Mapping[int, float]
) -> PlanResult:
    if len(layers) < 2 or any(not layer for layer in layers):
        raise ValueError("At least two non-empty graph layers are required")
    nodes = [layers[0][0]]
    for layer in layers[1:-1]:
        nodes.append(
            min(
                layer,
                key=lambda n: (abs(n.row) + abs(n.col), abs(n.row), abs(n.col), n.name),
            )
        )
    nodes.append(layers[-1][0])
    covered = frozenset().union(*(n.visible for n in nodes))
    return PlanResult(tuple(nodes), _score(covered, weights), covered)


def plan_greedy(
    layers: Sequence[Sequence[Node]], weights: Mapping[int, float]
) -> PlanResult:
    current = layers[0][0]
    nodes = [current]
    covered = set(current.visible)
    for layer in layers[1:]:
        choices = [n for n in layer if _neighbors(current, n)]
        if not choices:
            raise ValueError(f"No feasible edge from {current.name}")
        current = min(
            choices, key=lambda n: (-_score(n.visible - covered, weights), n.name)
        )
        nodes.append(current)
        covered.update(current.visible)
    frozen = frozenset(covered)
    return PlanResult(tuple(nodes), _score(frozen, weights), frozen)


def plan_beam(
    layers: Sequence[Sequence[Node]], weights: Mapping[int, float], beam_width: int = 5
) -> PlanResult:
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    start = layers[0][0]
    beam = [(tuple([start]), frozenset(start.visible))]
    for layer in layers[1:]:
        expanded = []
        for path, covered in beam:
            for candidate in layer:
                if _neighbors(path[-1], candidate):
                    expanded.append((path + (candidate,), covered | candidate.visible))
        if not expanded:
            raise ValueError(f"No feasible path into layer {layer[0].layer}")
        expanded.sort(
            key=lambda item: (-_score(item[1], weights), tuple(n.name for n in item[0]))
        )
        beam = expanded[:beam_width]
    path, covered = beam[0]
    return PlanResult(path, _score(covered, weights), covered)


def _mat3_transpose(m):
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))


def camera_center(w2c: Sequence[Sequence[float]]) -> Vec3:
    if len(w2c) != 4 or any(len(row) != 4 for row in w2c):
        raise ValueError("Camera transform must be 4x4")
    r = tuple(tuple(float(w2c[i][j]) for j in range(3)) for i in range(3))
    t = tuple(float(w2c[i][3]) for i in range(3))
    rt = _mat3_transpose(r)
    return tuple(-sum(rt[i][j] * t[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _quat_from_rotation(r):
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = (
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        )
    else:
        i = max(range(3), key=lambda k: r[k][k])
        j = (i + 1) % 3
        k = (i + 2) % 3
        s = math.sqrt(max(1e-15, 1.0 + r[i][i] - r[j][j] - r[k][k])) * 2
        xyz = [0.0, 0.0, 0.0]
        xyz[i] = 0.25 * s
        xyz[j] = (r[j][i] + r[i][j]) / s
        xyz[k] = (r[k][i] + r[i][k]) / s
        q = ((r[k][j] - r[j][k]) / s, *xyz)
    norm = math.sqrt(sum(x * x for x in q))
    return tuple(x / norm for x in q)


def _rotation_from_quat(q):
    w, x, y, z = q
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def _slerp(a, b, t):
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0:
        b = tuple(-x for x in b)
        dot = -dot
    if dot > 0.9995:
        q = tuple((1 - t) * x + t * y for x, y in zip(a, b))
        n = math.sqrt(sum(x * x for x in q))
        return tuple(x / n for x in q)
    theta = math.acos(max(-1, min(1, dot)))
    s = math.sin(theta)
    return tuple(
        math.sin((1 - t) * theta) / s * x + math.sin(t * theta) / s * y
        for x, y in zip(a, b)
    )


def _w2c_from_center_quat(center, q):
    c2w = _rotation_from_quat(q)
    r = _mat3_transpose(c2w)
    t = tuple(-sum(r[i][j] * center[j] for j in range(3)) for i in range(3))
    return tuple(tuple(r[i][j] for j in range(3)) + (t[i],) for i in range(3)) + (
        (0.0, 0.0, 0.0, 1.0),
    )


def _interpolate_pose(a: Node, b: Node, t: float):
    center = tuple((1 - t) * a.center[i] + t * b.center[i] for i in range(3))
    ra = _mat3_transpose(
        tuple(tuple(a.world_to_camera[i][j] for j in range(3)) for i in range(3))
    )
    rb = _mat3_transpose(
        tuple(tuple(b.world_to_camera[i][j] for j in range(3)) for i in range(3))
    )
    return center, _w2c_from_center_quat(
        center, _slerp(_quat_from_rotation(ra), _quat_from_rotation(rb), t)
    )


def resample_path(nodes: Sequence[Node], frame_count: int = 49) -> list[dict]:
    if len(nodes) < 2 or frame_count < 2:
        raise ValueError("Path and frame_count require at least two samples")
    lengths = [
        math.dist(nodes[i].center, nodes[i + 1].center) for i in range(len(nodes) - 1)
    ]
    total = sum(lengths)
    if total <= 1e-12:
        lengths = [1.0] * (len(nodes) - 1)
        total = sum(lengths)
    cumulative = [0.0]
    for x in lengths:
        cumulative.append(cumulative[-1] + x)
    frames = []
    for index in range(frame_count):
        target = total * index / (frame_count - 1)
        seg = min(
            len(lengths) - 1,
            next(
                (i for i in range(len(lengths)) if cumulative[i + 1] >= target),
                len(lengths) - 1,
            ),
        )
        t = (target - cumulative[seg]) / lengths[seg] if lengths[seg] > 0 else 0.0
        center, w2c = _interpolate_pose(nodes[seg], nodes[seg + 1], t)
        frames.append(
            {
                "index": index,
                "camera_center": list(center),
                "world_to_camera": [list(r) for r in w2c],
            }
        )
    frames[0]["camera_center"] = list(nodes[0].center)
    frames[0]["world_to_camera"] = [list(r) for r in nodes[0].world_to_camera]
    frames[-1]["camera_center"] = list(nodes[-1].center)
    frames[-1]["world_to_camera"] = [list(r) for r in nodes[-1].world_to_camera]
    return frames


def _normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    if n <= 1e-12:
        raise ValueError("Degenerate endpoint baseline")
    return tuple(x / n for x in v)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def visible_points(
    points: Sequence[Vec3], w2c: Mat4, focal: float, width: int, height: int
) -> frozenset[int]:
    nearest = {}
    cx = (width - 1) / 2
    cy = (height - 1) / 2
    for idx, p in enumerate(points):
        x = sum(w2c[0][j] * p[j] for j in range(3)) + w2c[0][3]
        y = sum(w2c[1][j] * p[j] for j in range(3)) + w2c[1][3]
        z = sum(w2c[2][j] * p[j] for j in range(3)) + w2c[2][3]
        if z > 1e-6:
            u = focal * x / z + cx
            v = focal * y / z + cy
            if 0 <= u < width and 0 <= v < height:
                pixel = (int(round(u)), int(round(v)))
                prior = nearest.get(pixel)
                if prior is None or z < prior[0]:
                    nearest[pixel] = (z, idx)
    return frozenset(item[1] for item in nearest.values())


def load_r0_scene(checkpoint: Path) -> Scene:
    meta = json.loads((Path(checkpoint) / "metadata.json").read_text())
    cfg = meta["config"]
    keyframes = tuple(sorted(meta["keyframes"], key=lambda k: k["info"]["name"]))
    for k in keyframes:
        camera_center(k["Rt"])
    return Scene(
        tuple(parse_binary_ply_xyz(Path(checkpoint) / "hierarchy.ply")),
        keyframes,
        int(cfg["width"]),
        int(cfg["height"]),
        float(cfg["f"]),
    )


def observation_weights(scene: Scene) -> dict[int, float]:
    real_sets = [
        visible_points(
            scene.points,
            tuple(tuple(float(x) for x in row) for row in k["Rt"]),
            scene.focal,
            scene.width,
            scene.height,
        )
        for k in scene.keyframes
    ]
    return coverage_weights(len(scene.points), real_sets, [])


def coverage_weights(
    point_count: int, real_visible_sets, previous_round_unions
) -> dict[int, float]:
    """Each real view and each prior trajectory union contributes at most one count."""
    counts = [0] * point_count
    for visible in list(real_visible_sets) + list(previous_round_unions):
        for idx in visible:
            if 0 <= idx < point_count:
                counts[idx] += 1
    return {i: 1.0 / (n + 1) for i, n in enumerate(counts)}


def build_layered_graph(
    scene: Scene,
    start_name: str,
    end_name: str,
    intermediate_layers: int = 6,
    offset_fraction: float = 0.15,
    previous_round_paths=(),
):
    byname = {k["info"]["name"]: k for k in scene.keyframes}
    a = byname[start_name]
    b = byname[end_name]
    wa = tuple(tuple(float(x) for x in row) for row in a["Rt"])
    wb = tuple(tuple(float(x) for x in row) for row in b["Rt"])
    ca, cb = camera_center(wa), camera_center(wb)
    direction = _normalize(tuple(cb[i] - ca[i] for i in range(3)))
    baseline = math.dist(ca, cb)
    c2wa = _mat3_transpose(tuple(row[:3] for row in wa[:3]))
    c2wb = _mat3_transpose(tuple(row[:3] for row in wb[:3]))
    up = _normalize(tuple(-(c2wa[i][1] + c2wb[i][1]) / 2 for i in range(3)))
    lateral = _normalize(_cross(direction, up))
    up = _normalize(_cross(lateral, direction))
    qa = _quat_from_rotation(c2wa)
    qb = _quat_from_rotation(c2wb)

    def make(name, layer, row, col, t, center, w2c):
        return Node(
            name,
            layer,
            row,
            col,
            center,
            w2c,
            visible_points(scene.points, w2c, scene.focal, scene.width, scene.height),
        )

    layers = [[make(start_name, 0, 0, 0, 0, ca, wa)]]
    for li in range(1, intermediate_layers + 1):
        t = li / (intermediate_layers + 1)
        base = tuple((1 - t) * ca[i] + t * cb[i] for i in range(3))
        nodes = []
        for row in (-1, 0, 1):
            for col in (-1, 0, 1):
                center = tuple(
                    base[i]
                    + baseline * offset_fraction * (col * lateral[i] + row * up[i])
                    for i in range(3)
                )
                w2c = _w2c_from_center_quat(center, _slerp(qa, qb, t))
                nodes.append(
                    make(f"L{li}_r{row:+d}_c{col:+d}", li, row, col, t, center, w2c)
                )
        layers.append(nodes)
    layers.append([make(end_name, intermediate_layers + 1, 0, 0, 1, cb, wb)])
    real_sets = [
        visible_points(
            scene.points,
            tuple(tuple(float(x) for x in row) for row in k["Rt"]),
            scene.focal,
            scene.width,
            scene.height,
        )
        for k in scene.keyframes
    ]
    history = []
    for path in previous_round_paths:
        union = set()
        for pose in path:
            union.update(
                visible_points(
                    scene.points,
                    tuple(tuple(float(x) for x in row) for row in pose),
                    scene.focal,
                    scene.width,
                    scene.height,
                )
            )
        history.append(union)
    return layers, coverage_weights(len(scene.points), real_sets, history)


def svg_document(
    paths: Mapping[str, Sequence[Node]], real_nodes: Sequence[Node]
) -> str:
    all_nodes = [n for nodes in paths.values() for n in nodes] + list(real_nodes)
    xs = [n.center[0] for n in all_nodes]
    zs = [n.center[2] for n in all_nodes]
    xmin, xmax = min(xs), max(xs)
    zmin, zmax = min(zs), max(zs)
    dx = max(xmax - xmin, 1e-9)
    dz = max(zmax - zmin, 1e-9)

    def xy(n):
        return (
            50 + 700 * (n.center[0] - xmin) / dx,
            550 - 500 * (n.center[2] - zmin) / dz,
        )

    colors = {"linear": "#377eb8", "greedy": "#ff7f00", "beam": "#4daf4a"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="620" viewBox="0 0 800 620">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="28" font-family="sans-serif" font-size="18">Top-down camera paths (X-Z)</text>',
    ]
    for n in real_nodes:
        x, y = xy(n)
        parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="#999"/>')
    for name, nodes in paths.items():
        points = " ".join(f"{xy(n)[0]:.3f},{xy(n)[1]:.3f}" for n in nodes)
        color = colors.get(name, "#984ea3")
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>'
        )
        for n in nodes:
            x, y = xy(n)
            parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}"/>')
    for i, (name, color) in enumerate(colors.items()):
        parts.append(
            f'<line x1="580" y1="{45+i*22}" x2="610" y2="{45+i*22}" stroke="{color}" stroke-width="4"/><text x="620" y="{50+i*22}" font-family="sans-serif" font-size="14">{name}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)
