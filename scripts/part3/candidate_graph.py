#!/usr/bin/env python3
"""Layered camera candidates around a fixed training-only trajectory."""
from __future__ import annotations

import math
from typing import Sequence

try:
    from .path_planning import (
        Node,
        Scene,
        camera_center,
        coverage_weights,
        plan_beam,
        plan_greedy,
        resample_path,
        visible_points,
    )
except ImportError:
    from path_planning import (
        Node,
        Scene,
        camera_center,
        coverage_weights,
        plan_beam,
        plan_greedy,
        resample_path,
        visible_points,
    )


def _normalize(vector: Sequence[float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(float(value) ** 2 for value in vector))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return tuple(float(value) / norm for value in vector)  # type: ignore[return-value]


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _matrix(row: dict) -> tuple[tuple[float, float, float, float], ...]:
    value = row.get("world_to_camera")
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(not isinstance(line, list) or len(line) != 4 for line in value)
    ):
        raise ValueError(f"invalid world_to_camera for {row.get('name')}")
    matrix = tuple(tuple(float(item) for item in line) for line in value)
    if not all(math.isfinite(item) for line in matrix for item in line):
        raise ValueError(f"non-finite world_to_camera for {row.get('name')}")
    return matrix


def _with_center(w2c, center):
    rotation = tuple(tuple(float(w2c[i][j]) for j in range(3)) for i in range(3))
    translation = tuple(
        -sum(rotation[i][j] * center[j] for j in range(3)) for i in range(3)
    )
    return tuple(rotation[i] + (translation[i],) for i in range(3)) + (
        (0.0, 0.0, 0.0, 1.0),
    )


def _camera_to_world(w2c):
    rotation = tuple(tuple(float(w2c[i][j]) for j in range(3)) for i in range(3))
    transpose = tuple(tuple(rotation[j][i] for j in range(3)) for i in range(3))
    translation = tuple(float(w2c[i][3]) for i in range(3))
    center = tuple(
        -sum(transpose[i][j] * translation[j] for j in range(3)) for i in range(3)
    )
    return [list(transpose[i]) + [center[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def _trajectory_diameter(centers) -> float:
    return max(
        math.dist(a, b) for index, a in enumerate(centers) for b in centers[index + 1 :]
    )


def _local_axes(matrices, centers, index):
    before = max(0, index - 1)
    after = min(len(centers) - 1, index + 1)
    tangent = tuple(centers[after][axis] - centers[before][axis] for axis in range(3))
    if math.sqrt(sum(value * value for value in tangent)) <= 1e-12:
        for radius in range(2, len(centers)):
            before, after = max(0, index - radius), min(
                len(centers) - 1, index + radius
            )
            tangent = tuple(
                centers[after][axis] - centers[before][axis] for axis in range(3)
            )
            if math.sqrt(sum(value * value for value in tangent)) > 1e-12:
                break
    tangent = _normalize(tangent)
    rotation = matrices[index]
    camera_up = tuple(-rotation[1][axis] for axis in range(3))
    lateral = _cross(tangent, camera_up)
    if math.sqrt(sum(value * value for value in lateral)) <= 1e-12:
        lateral = tuple(rotation[0][axis] for axis in range(3))
    lateral = _normalize(lateral)
    up = _normalize(_cross(lateral, tangent))
    return lateral, up


def build_centerline_graph(
    scene: Scene,
    trajectory: list[dict],
    clip: int,
    history_paths: Sequence[Sequence[Sequence[Sequence[float]]]] = (),
    intermediate_layers: int = 6,
    offset_fraction: float = 0.15,
):
    if len(trajectory) != 49 or [
        int(row.get("frame", -1)) for row in trajectory
    ] != list(range(49)):
        raise ValueError("centerline trajectory must contain frames 0..48")
    if intermediate_layers < 1 or offset_fraction <= 0:
        raise ValueError("planner layers and offset fraction must be positive")
    matrices = [_matrix(row) for row in trajectory]
    centers = [camera_center(matrix) for matrix in matrices]
    diameter = _trajectory_diameter(centers)
    if diameter <= 1e-9:
        raise ValueError("centerline trajectory has zero spatial extent")

    def make(name, layer, row, col, center, w2c):
        return Node(
            name=name,
            layer=layer,
            row=row,
            col=col,
            center=tuple(center),
            world_to_camera=tuple(tuple(value for value in line) for line in w2c),
            visible=visible_points(
                scene.points, w2c, scene.focal, scene.width, scene.height
            ),
        )

    layers = [[make(f"clip{clip:02d}_start", 0, 0, 0, centers[0], matrices[0])]]
    for layer in range(1, intermediate_layers + 1):
        index = round(layer * 48 / (intermediate_layers + 1))
        lateral, up = _local_axes(matrices, centers, index)
        nodes = []
        for row in (-1, 0, 1):
            for col in (-1, 0, 1):
                center = tuple(
                    centers[index][axis]
                    + diameter
                    * offset_fraction
                    * (col * lateral[axis] + row * up[axis])
                    for axis in range(3)
                )
                nodes.append(
                    make(
                        f"clip{clip:02d}_L{layer}_r{row:+d}_c{col:+d}",
                        layer,
                        row,
                        col,
                        center,
                        _with_center(matrices[index], center),
                    )
                )
        layers.append(nodes)
    layers.append(
        [
            make(
                f"clip{clip:02d}_end",
                intermediate_layers + 1,
                0,
                0,
                centers[-1],
                matrices[-1],
            )
        ]
    )

    real_visible = [
        visible_points(
            scene.points,
            _matrix({"world_to_camera": keyframe["Rt"]}),
            scene.focal,
            scene.width,
            scene.height,
        )
        for keyframe in scene.keyframes
    ]
    history_unions = []
    for path in history_paths:
        union = set()
        for pose in path:
            matrix = tuple(tuple(float(value) for value in line) for line in pose)
            union.update(
                visible_points(
                    scene.points, matrix, scene.focal, scene.width, scene.height
                )
            )
        history_unions.append(union)
    weights = coverage_weights(len(scene.points), real_visible, history_unions)
    return layers, weights
