"""Resource admission and validated artifacts shared by all Part 3 scenes."""

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def resource_snapshot():
    free = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    memory = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    return {
        "free_gpu_mib": int(free.splitlines()[0]),
        "available_host_gib": int(memory["MemAvailable"].split()[0]) / 1024**2,
        "disk_free_gib": shutil.disk_usage(ROOT).free / 1024**3,
    }


def validated_parent(parent):
    train = Path(parent) / "training"
    if not (train / "run.json").is_file():
        return None
    state = read_json(train / "run.json")
    if not state.get("final_delivery_complete"):
        return None
    assert (
        state["status"] == "completed"
        and read_json(train / "final/validation.json")["passed"]
    )
    selected = ROOT / state["selected_checkpoint"]
    assert (selected / "hierarchy.ply").is_file() and read_json(
        selected / "validation.json"
    )["passed"]
    return selected


def retryable_fixer_failure(text):
    return any(
        value in text.lower()
        for value in ("out of memory", "exit-9", "exit137", "killed")
    )


def split_source_manifest(source, clip, round_no, baseline):
    result = copy.deepcopy(source)
    result["pseudo"] = [row for row in result["pseudo"] if int(row["clip"]) == clip]
    result["trajectories"] = [
        rows for rows in result["trajectories"] if int(rows[0]["clip"]) == clip
    ]
    assert len(result["pseudo"]) == 47 and len(result["trajectories"]) == 1
    result.update(round=round_no, baseline=str(baseline))
    return result
