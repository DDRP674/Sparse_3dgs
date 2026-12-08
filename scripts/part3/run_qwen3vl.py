#!/usr/bin/env python3
"""Deterministic, local Qwen3-VL caption and reliability inference."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from PIL import Image

try:
    from .vlm_conditioning import (
        compose_gsfixer_prompt,
        extract_json_object,
        normalize_boxes,
        validate_caption_record,
    )
except ImportError:
    from vlm_conditioning import (
        compose_gsfixer_prompt,
        extract_json_object,
        normalize_boxes,
        validate_caption_record,
    )


ROOT = Path(__file__).resolve().parents[2]


def write(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cached_decision_valid(
    path: Path, name: str, source_path: Path, restored_path: Path
) -> bool:
    try:
        record = json.loads(Path(path).read_text())
        if record["name"] != name:
            return False
        normalize_boxes(record, 1000, 1000)
        return record["source"]["sha256"] == sha256(source_path) and record["restored"][
            "sha256"
        ] == sha256(restored_path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def build_caption_messages(images: list[Image.Image]) -> list[dict]:
    if len(images) != 2:
        raise ValueError("captioning requires the two real endpoint images")
    instruction = (
        "These are two real reference views of the same static scene. Describe only visible, shared scene identity. "
        "Then state which Gaussian-splat rendering artifacts GSFixer may repair and what coherent content it must preserve. "
        "Do not invent hidden objects or request stylistic redesign. Return exactly one JSON object and no prose: "
        '{"scene":"concise English scene description","repair":"specific artifacts to repair",'
        '"preserve":"identity, geometry, colors, lighting, and coherent regions to preserve"}.'
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "REFERENCE VIEW 1:"},
                {"type": "image", "image": images[0]},
                {"type": "text", "text": "REFERENCE VIEW 2:"},
                {"type": "image", "image": images[1]},
                {"type": "text", "text": instruction},
            ],
        }
    ]


def build_reliability_messages(
    source: Image.Image, restored: Image.Image
) -> list[dict]:
    instruction = (
        "Compare the SOURCE RENDER with the GSFixER RESTORATION at the identical camera pose. A reliable restoration "
        "may remove floaters, holes, blur, or broken Gaussian surfaces, but must not add objects, erase coherent objects, "
        "change scene layout, recolor large regions, or invent texture. Return exactly one JSON object and no prose: "
        '{"keep":true,"confidence":0.0,"unreliable_regions":[{"box_2d":[x1,y1,x2,y2],'
        '"reason":"brief reason"}]}. Coordinates use 0..1000 for the full image. Set keep=false only when most of the frame is unreliable.'
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "SOURCE RENDER:"},
                {"type": "image", "image": source},
                {"type": "text", "text": "GSFIXER RESTORATION:"},
                {"type": "image", "image": restored},
                {"type": "text", "text": instruction},
            ],
        }
    ]


def parse_caption_response(text: str) -> dict:
    return validate_caption_record(extract_json_object(text))


def parse_reliability_response(text: str) -> dict:
    record = extract_json_object(text)
    normalize_boxes(record, 1000, 1000)
    canonical = dict(record)
    canonical["confidence"] = float(record["confidence"])
    canonical["unreliable_regions"] = []
    for region in record["unreliable_regions"]:
        single = {
            "keep": record["keep"],
            "confidence": record["confidence"],
            "unreliable_regions": [region],
        }
        boxes = normalize_boxes(single, 1000, 1000)
        if boxes:
            canonical["unreliable_regions"].append(
                {"box_2d": list(boxes[0]), "reason": " ".join(region["reason"].split())}
            )
    return canonical


def load_model(model_path: Path):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = 512 * 512
        processor.image_processor.min_pixels = 224 * 224
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    return model, processor


def generate_response(
    model, processor, messages: list[dict], max_new_tokens: int = 192
) -> str:
    import torch

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
        )
    trimmed = [row[len(source) :] for source, row in zip(inputs.input_ids, output)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()


def retry_messages(messages: list[dict], invalid_response: str) -> list[dict]:
    return [
        *messages,
        {"role": "assistant", "content": [{"type": "text", "text": invalid_response}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "That response is invalid. Return exactly one valid JSON object matching the requested schema, with no prose or Markdown.",
                }
            ],
        },
    ]


def generate_valid(
    model, processor, messages: list[dict], parser, attempts: int = 3
) -> tuple[dict, list[str]]:
    responses = []
    current_messages = messages
    for _ in range(attempts):
        text = generate_response(model, processor, current_messages)
        responses.append(text)
        try:
            return parser(text), responses
        except (ValueError, KeyError, TypeError):
            current_messages = retry_messages(current_messages, text)
    raise ValueError(
        f"Qwen output remained invalid after {attempts} attempts: {responses}"
    )


def crop_endpoints(input_run: Path) -> tuple[list[Image.Image], list[Path]]:
    preprocessing = json.loads((input_run / "preprocessing.json").read_text())
    crop = tuple(preprocessing["crop_xyxy"])
    paths = [
        input_run / "input_sequence/00000.png",
        input_run / "input_sequence/00048.png",
    ]
    images = [Image.open(path).convert("RGB").crop(crop) for path in paths]
    return images, paths


def model_record(model_path: Path) -> dict:
    index = model_path / "model.safetensors.index.json"
    config = model_path / "config.json"
    weights = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    missing = [name for name in weights if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return {
        "path": str(model_path.resolve()),
        "config_sha256": sha256(config),
        "index_sha256": sha256(index),
        "shards": [
            {"name": name, "bytes": (model_path / name).stat().st_size}
            for name in weights
        ],
    }


def caption(args) -> None:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "running",
        "task": "caption",
        "started_at": dt.datetime.now().astimezone().isoformat(),
    }
    write(out / "run.json", state)
    started = time.perf_counter()
    try:
        images, paths = crop_endpoints(args.input_run.resolve())
        model, processor = load_model(args.model.resolve())
        record, responses = generate_valid(
            model, processor, build_caption_messages(images), parse_caption_response
        )
        prompt = compose_gsfixer_prompt(record)
        (out / "prompt.txt").write_text(prompt + "\n")
        write(
            out / "analysis.json",
            {
                "record": record,
                "raw_responses": responses,
                "prompt": prompt,
                "prompt_sha256": sha256(out / "prompt.txt"),
                "inputs": [
                    {"path": str(path.resolve()), "sha256": sha256(path)}
                    for path in paths
                ],
                "model": model_record(args.model.resolve()),
                "generation": {
                    "do_sample": False,
                    "max_new_tokens": 192,
                    "attempts_used": len(responses),
                },
            },
        )
        state.update(status="completed", prompt=str((out / "prompt.txt").resolve()))
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        state.update(
            finished_at=dt.datetime.now().astimezone().isoformat(),
            wall_seconds=time.perf_counter() - started,
        )
        write(out / "run.json", state)


def reliability(args) -> None:
    out = args.out.resolve()
    per_frame = out / "frames"
    if args.resume:
        if not out.is_dir() or not per_frame.is_dir():
            raise FileNotFoundError(out)
        state = json.loads((out / "run.json").read_text())
        if state.get("task") != "reliability" or state.get("status") == "completed":
            raise ValueError(
                "reliability resume requires an incomplete reliability artifact"
            )
        state.update(
            status="running", resumed_at=dt.datetime.now().astimezone().isoformat()
        )
        state.pop("error", None)
    else:
        out.mkdir(parents=True, exist_ok=False)
        per_frame.mkdir()
        state = {
            "status": "running",
            "task": "reliability",
            "started_at": dt.datetime.now().astimezone().isoformat(),
        }
    write(out / "run.json", state)
    started = time.perf_counter()
    try:
        manifest = json.loads(args.source_manifest.read_text())
        input_run = args.input_run.resolve()
        result_run = args.result_run.resolve()
        preprocessing = json.loads((input_run / "preprocessing.json").read_text())
        crop = tuple(preprocessing["crop_xyxy"])
        decisions = {}
        pending = []
        for row in manifest["pseudo"]:
            frame = int(row["frame"])
            source_path = input_run / f"input_sequence/{frame:05d}.png"
            restored_path = result_run / f"restored_valid_rgb/{frame:05d}.png"
            cached = per_frame / f"{frame:05d}.json"
            if cached_decision_valid(cached, row["name"], source_path, restored_path):
                decisions[row["name"]] = json.loads(cached.read_text())
            else:
                pending.append((row, frame, source_path, restored_path, cached))
        model = processor = None
        if pending:
            model, processor = load_model(args.model.resolve())
        for row, frame, source_path, restored_path, cached in pending:
            source = Image.open(source_path).convert("RGB").crop(crop)
            restored = Image.open(restored_path).convert("RGB")
            record, responses = generate_valid(
                model,
                processor,
                build_reliability_messages(source, restored),
                parse_reliability_response,
            )
            decision = {
                **record,
                "name": row["name"],
                "source": {"path": str(source_path), "sha256": sha256(source_path)},
                "restored": {
                    "path": str(restored_path),
                    "sha256": sha256(restored_path),
                },
                "raw_responses": responses,
                "attempts_used": len(responses),
            }
            write(cached, decision)
            decisions[row["name"]] = decision
            state.update(completed_frames=len(decisions), current_frame=row["name"])
            write(out / "run.json", state)
        write(
            out / "decisions.json",
            {"model": model_record(args.model.resolve()), "decisions": decisions},
        )
        state.update(status="completed", completed_frames=len(decisions))
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        state.update(
            finished_at=dt.datetime.now().astimezone().isoformat(),
            wall_seconds=time.perf_counter() - started,
        )
        write(out / "run.json", state)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="task", required=True)
    for name in ("caption", "reliability"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--input-run", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name == "reliability":
            sub.add_argument("--source-manifest", type=Path, required=True)
            sub.add_argument("--result-run", type=Path, required=True)
            sub.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    globals()[args.task](args)


if __name__ == "__main__":
    main()
