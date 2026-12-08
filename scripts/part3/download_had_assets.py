#!/usr/bin/env python3
"""Install the pinned official HAD source and hallucination checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request


ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/xiliu8006/HAD.git"
CHECKPOINT_URL = "https://drive.usercontent.google.com/download?id=1004LRTsUr0k1D42Ivcg2Q2Zbzjx2mVCg&export=download&confirm=t"
CHECKPOINT_SHA256 = "dd272986eaded1eee8058af4cc619ec94c0dab320942e2549db6d1ea84a2acce"
DEFAULT_SOURCE = ROOT / "third_party/HAD"
DEFAULT_CHECKPOINT = (
    ROOT
    / "weights/part3/HAD/LVSM_decoder_only_conf_Resi_unet_512/ckpt_0000000000010000.pt"
)


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checkpoint_matches(path: Path, expected: str = CHECKPOINT_SHA256) -> bool:
    try:
        return Path(path).is_file() and file_sha256(path) == expected
    except OSError:
        return False


def install_downloaded_checkpoint(
    downloaded: Path, destination: Path, expected: str = CHECKPOINT_SHA256
) -> None:
    downloaded = Path(downloaded)
    destination = Path(destination)
    if not checkpoint_matches(downloaded, expected):
        raise ValueError(f"downloaded HAD checkpoint SHA256 mismatch: {downloaded}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(downloaded, destination)


def install_source(source: Path) -> str:
    source = Path(source)
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", REPOSITORY, str(source)], check=True
        )
    if (
        not (source / ".git").is_dir()
        or not (source / "scripts/run_lvsm_hallucination.py").is_file()
    ):
        raise ValueError(f"existing HAD source is incomplete: {source}")
    origin = subprocess.check_output(
        ["git", "-C", str(source), "remote", "get-url", "origin"], text=True
    ).strip()
    if origin.rstrip("/").removesuffix(".git") != REPOSITORY.rstrip("/").removesuffix(
        ".git"
    ):
        raise ValueError(f"unexpected HAD origin: {origin}")
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()


def download_checkpoint(destination: Path) -> None:
    destination = Path(destination)
    if checkpoint_matches(destination):
        return
    if destination.exists():
        raise ValueError(
            f"existing HAD checkpoint has wrong SHA256; preserved at {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".download")
    if temporary.exists():
        temporary.unlink()
    request = urllib.request.Request(
        CHECKPOINT_URL, headers={"User-Agent": "Mozilla/5.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open(
            "wb"
        ) as handle:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        install_downloaded_checkpoint(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    revision = install_source(args.source)
    download_checkpoint(args.checkpoint)
    record = {
        "source": str(args.source.resolve()),
        "revision": revision,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
    }
    record_path = args.checkpoint.parent / "verified.json"
    temporary = record_path.with_name(record_path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, record_path)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
