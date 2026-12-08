"""Check the lightweight source package without downloading data or running a GPU job."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    required = [
        "README.md",
        "requirements.txt",
        "requirements-inference.txt",
        "scripts/prepare_data.py",
        "scripts/run_part1.py",
        "scripts/run_part2.py",
        "scripts/part3/run_part3.py",
        "configs/repositories.json",
        "configs/weights.json",
    ]
    for name in required:
        assert (ROOT / name).is_file(), name
    banned = {
        ".log",
        ".pt",
        ".pth",
        ".safetensors",
        ".ply",
        ".npz",
        ".so",
        ".o",
        ".mp4",
        ".webm",
        ".pyc",
    }
    total = count = 0
    for path in ROOT.rglob("*"):
        assert not path.is_symlink(), f"External link in submission: {path}"
        if not path.is_file():
            continue
        assert path.suffix not in banned, path
        assert "__pycache__" not in path.parts and ".git" not in path.parts, path
        total += path.stat().st_size
        count += 1
        if path.suffix == ".py":
            compile(path.read_text(), str(path), "exec")
        if path.suffix == ".json":
            json.loads(path.read_text())
        if path.suffix in {".py", ".txt", ".json"}:
            assert not re.search(r"/data/disk[0-9]+/home/", path.read_text()), path
            assert not re.search(r"/var/tmp/[a-z]+[0-9]+_", path.read_text()), path
    assert total < 5 * 1024**2, f"Submission exceeds 5 MiB: {total}"
    for slug, sparse, clips in (
        ("dl3dv2", 11, 7),
        ("re10k1", 10, 4),
        ("waymo405841", 20, 16),
        ("bonsai", 9, 7),
    ):
        config = json.loads((ROOT / "configs/scenes" / f"{slug}.json").read_text())
        split = json.loads((ROOT / "configs/splits" / f"{slug}.json").read_text())
        assert not set(split["train_images"]) & set(split["test_images"])
        assert set(split["sparse_train_images"]) <= set(split["train_images"])
        assert len(split["sparse_train_images"]) == sparse
        plan = json.loads((ROOT / config["sampling_plan"]).read_text())
        assert len(plan["clips"]) == clips
        assert all(len(clip["camera_to_world"]) == 49 for clip in plan["clips"])
        for clip in plan["clips"]:
            assert set(clip["reference_images"]) <= set(split["sparse_train_images"])
    for target in re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text()):
        if "://" not in target:
            assert (ROOT / target).exists(), target
    print(
        f"Verified {count} files, {total / 1024**2:.2f} MiB; four scene configs and source syntax pass."
    )


if __name__ == "__main__":
    main()
