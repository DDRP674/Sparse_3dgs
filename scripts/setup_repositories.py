"""Fetch pinned upstream sources, apply the supplied code overlays, and build CUDA ops."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*command, cwd=ROOT):
    subprocess.run(list(map(str, command)), cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=["gs", "i3dgs", "sources"], default="sources"
    )
    args = parser.parse_args()
    repositories = json.loads((ROOT / "configs/repositories.json").read_text())
    for name, record in repositories.items():
        destination = ROOT / "third_party" / name
        if not destination.exists():
            destination.mkdir(parents=True)
            run("git", "init", destination)
            run("git", "-C", destination, "remote", "add", "origin", record["url"])
            run(
                "git",
                "-C",
                destination,
                "fetch",
                "--depth",
                "1",
                "origin",
                record["revision"],
            )
            run("git", "-C", destination, "checkout", "--detach", "FETCH_HEAD")
            run(
                "git", "-C", destination, "submodule", "update", "--init", "--recursive"
            )
        current = subprocess.check_output(
            ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
        ).strip()
        if current != record["revision"]:
            raise RuntimeError(
                f"{name} has revision {current}, expected {record['revision']}"
            )
        for marker in ("SOURCE_COMMIT.txt", "SOURCE_REVISION"):
            (destination / marker).write_text(current + "\n")
        overlay = ROOT / "overrides" / name
        if overlay.exists():
            shutil.copytree(overlay, destination, dirs_exist_ok=True)
    if args.backend == "sources":
        return
    backend = (
        ROOT
        / "third_party"
        / ("gaussian-splatting" if args.backend == "gs" else "i3dgs")
    )
    for name in ("simple-knn", "diff-gaussian-rasterization"):
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            backend / "submodules" / name,
        )
    if args.backend == "gs":
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            ROOT / "third_party/gaussian-splatting/submodules/fused-ssim",
        )
    else:
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-build-isolation",
            "-r",
            ROOT / "requirements-i3dgs.txt",
        )


if __name__ == "__main__":
    main()
