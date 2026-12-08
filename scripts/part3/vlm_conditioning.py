"""Pure parsing and validation for auditable Qwen3-VL conditioning."""

from __future__ import annotations

import json
import math


QUALITY_SUFFIX = (
    "The video is high quality and the view is clear. High quality, masterpiece, "
    "best quality, highres, ultra-detailed."
)


def extract_json_object(text: str) -> dict:
    """Return the only JSON object embedded in a model response."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty model response")
    decoder = json.JSONDecoder()
    matches = []
    index = 0
    while index < len(text):
        if text[index] != "{":
            index += 1
            continue
        try:
            value, consumed = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            index += 1
            continue
        if isinstance(value, dict):
            matches.append(value)
            index += consumed
        else:
            index += 1
    if len(matches) != 1:
        raise ValueError(f"expected exactly one JSON object, found {len(matches)}")
    return matches[0]


def _required_text(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be non-empty text")
    return " ".join(value.split())


def validate_caption_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("caption must be a JSON object")
    result = {
        key: _required_text(record, key) for key in ("scene", "repair", "preserve")
    }
    if any(len(value) > 600 for value in result.values()):
        raise ValueError("caption field is too long")
    if len(compose_gsfixer_prompt(result).split()) > 120:
        raise ValueError("combined GSFixer prompt exceeds 120 words")
    return result


def compose_gsfixer_prompt(record: dict) -> str:
    scene = _required_text(record, "scene").rstrip(".")
    repair = _required_text(record, "repair").rstrip(".")
    preserve = _required_text(record, "preserve").rstrip(".")
    prompt = (
        f"{scene}. Repair only: {repair}. Preserve: {preserve}. "
        "Do not redesign the scene, add objects, remove coherent objects, or alter already coherent regions. "
        f"{QUALITY_SUFFIX}"
    )
    if len(prompt.split()) > 120:
        raise ValueError("combined GSFixer prompt exceeds 120 words")
    return prompt


def normalize_boxes(
    record: dict, width: int, height: int
) -> list[tuple[int, int, int, int]]:
    """Validate a reliability record and map 0..1000 boxes to image pixels."""
    if not isinstance(record, dict) or type(record.get("keep")) is not bool:
        raise ValueError("keep must be boolean")
    confidence = record.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be finite and in [0,1]")
    regions = record.get("unreliable_regions")
    if not isinstance(regions, list):
        raise ValueError("unreliable_regions must be a list")
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    boxes = []
    for region in regions:
        if (
            not isinstance(region, dict)
            or not isinstance(region.get("reason"), str)
            or not region["reason"].strip()
        ):
            raise ValueError("every unreliable region needs a reason")
        box = region.get("box_2d")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
                for v in box
            )
        ):
            raise ValueError("box_2d must contain four finite numbers")
        x1, x2 = sorted(
            (max(0.0, min(1000.0, float(box[0]))), max(0.0, min(1000.0, float(box[2]))))
        )
        y1, y2 = sorted(
            (max(0.0, min(1000.0, float(box[1]))), max(0.0, min(1000.0, float(box[3]))))
        )
        pixels = (
            round(x1 * width / 1000),
            round(y1 * height / 1000),
            round(x2 * width / 1000),
            round(y2 * height / 1000),
        )
        if pixels[0] < pixels[2] and pixels[1] < pixels[3]:
            boxes.append(pixels)
    return boxes
