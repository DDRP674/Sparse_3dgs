"""Run two-round generative refinement for any configured scene."""

import argparse
import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from common import validated_parent, retryable_fixer_failure
from candidate_graph import _camera_to_world
from path_planning import (
    Node,
    camera_center,
    resample_path,
    load_r0_scene,
    plan_greedy,
    plan_beam,
)
from candidate_graph import build_centerline_graph
from common import read_json, write_json, resource_snapshot
from run_linear_fixer_queue_item import valid as valid_restoration

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/part3"
BASE = R0 = EVAL = POINTER = None
SCENE = ""
METHODS = ()
CLIP_COUNT = 0


def linear_plan(destination, specification):
    """Map the recorded training-only plan to the current R0 coordinate system."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from part1_evaluation import fit_sim3
    from PIL import Image, ImageDraw

    metadata = read_json(R0 / "metadata.json")
    keys = sorted(metadata["keyframes"], key=lambda key: key["info"]["name"])
    indices = {key["info"]["name"]: index for index, key in enumerate(keys)}
    archived = read_json(ROOT / specification["sampling_plan"])
    old = {row["name"]: row["world_to_camera"] for row in archived["training_cameras"]}
    shared = [key for key in keys if key["info"]["name"] in old]
    if len(shared) < 3:
        raise ValueError(
            "Recorded path requires at least three corresponding registered training cameras"
        )
    old_centers = np.array([camera_center(old[key["info"]["name"]]) for key in shared])
    new_centers = np.array([camera_center(key["Rt"]) for key in shared])
    scale, rotation, translation = fit_sim3(old_centers, new_centers)
    clips = []
    for index, clip in enumerate(archived["clips"]):
        names = clip["reference_images"]
        if any(name not in indices for name in names):
            raise ValueError(f"R0 is missing a path reference camera: {names}")
        poses = []
        for original in clip["camera_to_world"]:
            matrix = np.array(original, dtype=float)
            pose = np.eye(4)
            pose[:3, :3] = rotation @ matrix[:3, :3]
            pose[:3, 3] = scale * rotation @ matrix[:3, 3] + translation
            poses.append(pose.tolist())
        poses[0] = _camera_to_world(keys[indices[names[0]]]["Rt"])
        poses[-1] = _camera_to_world(keys[indices[names[1]]]["Rt"])
        clips.append(
            dict(
                index=index,
                reference_images=names,
                reference_indices=[indices[name] for name in names],
                camera_to_world=poses,
            )
        )
    write_json(
        destination / "sampling_plan.json",
        {"config": {"scene": SCENE, "test_rgb_used": False}, "clips": clips},
    )
    write_json(
        destination / "training_alignment.json",
        {
            "scale": float(scale),
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
            "training_correspondences": len(shared),
            "test_rgb_used": False,
        },
    )
    centers = np.array([camera_center(key["Rt"]) for key in keys])
    xy = centers[:, [0, 2]]
    low, high = xy.min(axis=0), xy.max(axis=0)
    factor = 650 / max(float((high - low).max()), 1e-8)
    points = [(35 + float(x) * factor, 35 + float(y) * factor) for x, y in xy - low]
    image = Image.new("RGB", (720, 720), "white")
    draw = ImageDraw.Draw(image)
    for x, y in points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#23364b")
    image.save(destination / "trajectory.png")


def plan_cameras(
    out, checkpoint, history, *, source, prepared, clip_count, method="greedy"
):
    scene = load_r0_scene(checkpoint)
    trajectories = read_json(source)["trajectories"]
    assert len(trajectories) == clip_count
    paths, scores = [], []
    for clip, trajectory in enumerate(trajectories, 1):
        layers, weights = build_centerline_graph(
            scene, trajectory, clip, history + paths
        )
        plan = (
            plan_greedy(layers, weights)
            if method == "greedy"
            else plan_beam(layers, weights, beam_width=5)
        )
        poses = resample_path(plan.nodes, 49)
        old = prepared / f"clip{clip:02d}"
        cameras = read_json(old / "cameras.json")
        for row, pose in zip(cameras["frames"][1:-1], poses[1:-1]):
            row["world_to_camera"] = pose["world_to_camera"]
            row["camera_to_world"] = _camera_to_world(row["world_to_camera"])
        paths.append([row["world_to_camera"] for row in cameras["frames"]])
        scores.append(dict(clip=clip, score=plan.score, covered=len(plan.covered)))
        folder = out / old.name
        write_json(folder / "cameras.json", cameras)
        for name in ("input_sequence", "preprocessing.json"):
            (folder / name).symlink_to(
                old / name, target_is_directory=(old / name).is_dir()
            )
    write_json(
        out / "plan.json",
        dict(scores=scores, candidate_count=clip_count * 47, test_rgb_used=False),
    )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "original_linear",
            "distributed_local",
            "greedy",
            "beam",
            "had",
            "vlm",
        ],
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    global BASE, R0, EVAL, SCENE, POINTER, METHODS, CLIP_COUNT
    specification = read_json(args.config)
    SCENE = specification["scene"]
    BASE = ROOT / specification["part2_sparse_run"]
    R0 = BASE / "model"
    EVAL = ROOT / specification["part2_sparse_evaluation"]
    METHODS = tuple(args.methods or specification["methods"])
    archived = read_json(ROOT / specification["sampling_plan"])
    CLIP_COUNT = len(archived["clips"])
    out = (args.out or ROOT / "outputs/part3" / specification["slug"]).absolute()
    POINTER = out / "status.json"
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "run.json"
    state = (
        read_json(state_path)
        if state_path.exists()
        else {
            "scene": SCENE,
            "status": "running",
            "method_order": METHODS,
            "candidate_count": CLIP_COUNT * 47,
            "rounds": [],
            "run": str(out),
        }
    )
    if state.get("scene") != SCENE or tuple(state["method_order"]) != METHODS:
        raise ValueError("Existing output belongs to a different scene or method order")
    environment = os.environ.copy()
    environment.update(
        PROJECT4_ROOT=str(ROOT),
        PYTHONPATH=environment.get("PYTHONPATH", ""),
        TORCH_HOME=str(ROOT / "torch_cache"),
        PART3_STABLE_RASTERIZER="1",
        MPLCONFIGDIR=str(out / ".matplotlib"),
        PART3_INFERENCE_ROOT=str(out / "restorations"),
    )

    def save(stage, **fields):
        if stage != "waiting_for_resources":
            for key in (
                "free_gpu_mib",
                "available_host_gib",
                "disk_free_gib",
                "next_stage",
            ):
                state.pop(key, None)
        state.update(
            stage=stage,
            updated_at=datetime.datetime.now().astimezone().isoformat(),
            **fields,
        )
        if state["status"] != "failed":
            state.pop("error", None)
        try:
            write_json(state_path, state)
            write_json(POINTER, state)
        except OSError as error:
            if error.errno != errno.ENOSPC or stage != "waiting_for_resources":
                raise
            # The existing valid state remains on disk. Avoid further log writes
            # until a subsequent resource poll can persist the new state.
            return
        print(stage, fields, flush=True)

    def call(folder, stage, script, arguments, gpu=0, host=6, retry=False):
        attempts = 3 if retry else 1
        for attempt in range(1, attempts + 1):
            while gpu:
                resources = resource_snapshot()
                required_gpu = max(gpu, 40) if retry and attempt > 1 else gpu
                if (
                    resources["free_gpu_mib"] >= required_gpu * 1024
                    and resources["available_host_gib"] >= host
                    and resources["disk_free_gib"] >= 3.5
                ):
                    break
                save("waiting_for_resources", next_stage=stage, **resources)
                time.sleep(30)
            name = stage if not retry else f"{stage}_{attempt:02d}"
            log = folder / f"{name}.log"
            if log.exists():
                name += "_" + str(time.time_ns())
                log = folder / f"{name}.log"
            options = [
                str(folder / name) if value == "{attempt_dir}" else str(value)
                for value in arguments
            ]
            save(stage, log=str(log))
            with log.open("w") as stream:
                code = subprocess.call(
                    [sys.executable, "-u", str(SCRIPTS / script), *options],
                    cwd=ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            if code == 0:
                return log
            if (
                not retry
                or attempt == attempts
                or not retryable_fixer_failure(log.read_text(errors="replace"))
            ):
                raise RuntimeError(f"{stage} exited {code}; see {log}")
            time.sleep(30)

    try:
        save("preparing", status="running")
        template = out / "linear_plan"
        if not (template / "sampling_plan.json").is_file():
            linear_plan(template, specification)
        config_path = out / "render_config.json"
        config = {
            "scene": SCENE,
            "training_run": str(BASE.relative_to(ROOT)),
            "checkpoint": "model",
            "image_size_wh": specification["image_size_wh"],
            "source_size_wh": specification["image_size_wh"],
            "native_render_wh": (
                [480, 480]
                if specification["image_size_wh"][0]
                == specification["image_size_wh"][1]
                else [720, 480]
            ),
            "evaluation": str(EVAL.relative_to(ROOT)),
            "prepared_scene": specification["prepared_scene"],
            "pad_ltrb": (
                [120, 0, 120, 0]
                if specification["image_size_wh"][0]
                == specification["image_size_wh"][1]
                else [0, 0, 0, 0]
            ),
            "model_input_wh": [720, 480],
            "output_parent": str((out / "prepared").relative_to(ROOT)),
        }
        write_json(config_path, config)
        prepared_record = out / "prepared.json"
        if prepared_record.exists():
            prepared = Path(read_json(prepared_record)["run"])
            assert read_json(prepared / "run.json")["status"] == "completed"
        else:
            log = call(
                out,
                "render_r0",
                "render_linear_scene_inputs.py",
                ["--config", config_path, "--plan-run", template],
                gpu=16,
            )
            prepared = Path(log.read_text().splitlines()[-1])
            assert read_json(prepared / "run.json")["status"] == "completed"
            write_json(prepared_record, {"run": str(prepared)})
        source = out / "planning_source.json"
        assert len(read_json(prepared / "camera_and_size_manifest.json")["real"]) >= 3
        trajectories = []
        for clip in range(1, CLIP_COUNT + 1):
            cameras = read_json(prepared / f"clip{clip:02d}" / "cameras.json")["frames"]
            assert len(cameras) == 49
            trajectories.append(
                [
                    {"frame": row["index"], "world_to_camera": row["world_to_camera"]}
                    for row in cameras
                ]
            )
        write_json(
            source,
            {"scene": SCENE, "trajectories": trajectories, "test_rgb_used": False},
        )
        if args.prepare_only:
            save("inputs_ready", status="prepared")
            return

        shared_r1_results = out / "shared_r1_results.json"
        for method in METHODS:
            baseline, evaluation, history = R0, EVAL, []
            for round_number in (1, 2):
                folder = out / method / f"round{round_number}"
                folder.mkdir(parents=True, exist_ok=True)
                save("preparing_round", method=method, round=round_number)
                masked = folder / "masked"
                training_parent = (
                    masked if method in ("distributed_local", "had", "vlm") else folder
                )
                record = next(
                    (
                        r
                        for r in state["rounds"]
                        if r["method"] == method and r["round"] == round_number
                    ),
                    None,
                )
                if record:
                    baseline = validated_parent(training_parent)
                    assert baseline is not None
                    if method in ("greedy", "beam"):
                        history = [
                            [
                                row["world_to_camera"]
                                for row in read_json(
                                    folder
                                    / "planned"
                                    / f"clip{clip:02d}"
                                    / "cameras.json"
                                )["frames"]
                            ]
                            for clip in range(1, CLIP_COUNT + 1)
                        ]
                    if round_number == 1:
                        evaluation = folder / "parent_evaluation"
                    continue

                frozen = prepared
                if method in ("greedy", "beam") or round_number == 2:
                    planned = prepared
                    if method in ("greedy", "beam"):
                        planned = folder / "planned"
                        if not (planned / "plan.json").is_file():
                            history = plan_cameras(
                                planned,
                                baseline,
                                history,
                                source=source,
                                prepared=prepared,
                                clip_count=CLIP_COUNT,
                                method=method,
                            )
                        else:
                            history = [
                                [
                                    row["world_to_camera"]
                                    for row in read_json(
                                        planned / f"clip{clip:02d}" / "cameras.json"
                                    )["frames"]
                                ]
                                for clip in range(1, CLIP_COUNT + 1)
                            ]
                    frozen = folder / "frozen_inputs"
                    if (frozen / "run.json").is_file():
                        assert read_json(frozen / "run.json")["status"] == "completed"
                    else:
                        call(
                            folder,
                            "rerender",
                            "rerender_frozen_scene_inputs.py",
                            [
                                "--prepared",
                                planned,
                                "--checkpoint",
                                baseline,
                                "--options",
                                BASE / "resolved_options.json",
                                "--out",
                                frozen,
                            ],
                            gpu=16,
                        )

                if (
                    method in ("distributed_local", "had", "vlm")
                    and round_number == 1
                    and shared_r1_results.exists()
                ):
                    results = read_json(shared_r1_results)
                    for clip, result in enumerate(results, 1):
                        assert valid_restoration(
                            ROOT / result, (frozen / f"clip{clip:02d}").resolve()
                        )
                else:
                    results = []
                    for clip in range(1, CLIP_COUNT + 1):
                        input_run = frozen / f"clip{clip:02d}"
                        result_record = folder / f"clip{clip:02d}_result.json"
                        if result_record.exists():
                            assert valid_restoration(
                                ROOT / read_json(result_record)["result_run"],
                                input_run.resolve(),
                            )
                        else:
                            call(
                                folder,
                                f"clip{clip:02d}_gsfixer",
                                "run_linear_fixer_queue_item.py",
                                [
                                    "--input-run",
                                    input_run,
                                    "--result",
                                    result_record,
                                    "--out",
                                    "{attempt_dir}",
                                ],
                                gpu=28,
                                host=12,
                                retry=True,
                            )
                        results.append(read_json(result_record)["result_run"])
                assert len(results) == CLIP_COUNT
                results_path = folder / "results.json"
                write_json(results_path, results)
                if method == "original_linear" and round_number == 1:
                    write_json(shared_r1_results, results)
                inputs = folder / "refinement"
                if not (inputs / "run.json").is_file():
                    call(
                        folder,
                        "prepare",
                        "prepare_scene_refinement.py",
                        [
                            "--scene",
                            SCENE,
                            "--base-run",
                            BASE.relative_to(ROOT),
                            "--data-root",
                            specification["prepared_scene"],
                            "--round",
                            round_number,
                            "--prepared",
                            frozen,
                            "--results",
                            results_path,
                            "--baseline",
                            baseline.relative_to(ROOT),
                            "--evaluation",
                            evaluation.relative_to(ROOT),
                            "--out-root",
                            inputs.relative_to(ROOT),
                        ],
                    )
                inputs_state = read_json(inputs / "run.json")
                assert inputs_state["status"] == "completed"
                if method in ("distributed_local", "had", "vlm"):
                    options = [
                        "--out",
                        masked,
                        "--inputs",
                        inputs,
                        "--prepared",
                        frozen,
                        "--reliability",
                        {"distributed_local": "geometry", "had": "had", "vlm": "vlm"}[
                            method
                        ],
                    ]
                    if masked.exists():
                        options.append("--resume")
                    call(
                        folder,
                        "filter_and_train",
                        "train_masked.py",
                        options,
                        gpu=24,
                        host=8,
                    )
                else:
                    options = [
                        "--manifest",
                        inputs_state["manifest"],
                        "--config",
                        inputs_state["config"],
                        "--out",
                        folder / "training",
                    ]
                    previous = folder / "training/run.json"
                    if previous.exists():
                        checkpoint = read_json(previous).get("latest_checkpoint")
                        if not checkpoint:
                            raise RuntimeError(
                                f"Training folder has no validated recovery checkpoint: {previous}"
                            )
                        candidate = ROOT / checkpoint
                        assert (candidate / "resume.pt").is_file() and read_json(
                            candidate / "validation.json"
                        )["passed"]
                        recovery = folder / "recovery" / str(time.time_ns())
                        recovery.parent.mkdir(exist_ok=True)
                        relative_checkpoint = candidate.relative_to(folder / "training")
                        (folder / "training").rename(recovery)
                        candidate = recovery / relative_checkpoint
                        options.extend(["--resume", candidate])
                    call(
                        folder,
                        "train",
                        ROOT / inputs_state["trainer"],
                        options,
                        gpu=24,
                        host=8,
                    )
                baseline = validated_parent(training_parent)
                assert baseline is not None
                state["rounds"].append(
                    {
                        "method": method,
                        "round": round_number,
                        "training": str(training_parent / "training"),
                        "checkpoint": str(baseline),
                    }
                )
                if round_number == 1:
                    evaluation = folder / "parent_evaluation"
                    evaluation.mkdir(exist_ok=True)
                    summary = read_json(training_parent / "training/final/summary.json")
                    write_json(
                        evaluation / "summary.json",
                        dict(summary, train=summary["real"]),
                    )
                    for name in ("alignment.json", "test_exposure_and_cameras.json"):
                        shutil.copy2(EVAL / name, evaluation / name)
                save("round_completed")
                # Each round starts a fresh optimizer from the parent's selected
                # model. Completed-round optimizer payloads have no later consumer.
                training = training_parent / "training"
                for payload in (training / "checkpoints").glob("*/resume.pt"):
                    if not payload.is_file():
                        continue
                    assert payload.with_name("hierarchy.ply").is_file()
                    with payload.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    entry = {
                        "path": str(payload),
                        "sha256": digest,
                        "bytes": payload.stat().st_size,
                        "reason": "Round passed final validation; preserve selected model, metrics and previews.",
                    }
                    payload.unlink()
                    with (out / "checkpoint_cleanup.jsonl").open("a") as stream:
                        stream.write(json.dumps(entry) + "\n")
        save("completed", status="completed")
    except Exception:
        save("failed", status="failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
