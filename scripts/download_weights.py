"""Download the pinned weight catalog into ignored local folders."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=["part1", "part2", "part3", "had", "vlm", "all"],
        required=True,
    )
    args = parser.parse_args()
    catalog = json.loads((ROOT / "configs/weight_catalog.json").read_text())
    from huggingface_hub import snapshot_download

    for name, record in catalog.items():
        if args.group != "all" and args.group not in record["groups"]:
            continue
        destination = ROOT / record["destination"]
        if record.get("url"):
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".download")
            urllib.request.urlretrieve(record["url"], temporary)
            with temporary.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != record["sha256"]:
                temporary.unlink()
                raise ValueError(f"SHA256 mismatch for {name}")
            temporary.replace(destination)
        else:
            snapshot_download(
                repo_id=record["repo_id"],
                revision=record["revision"],
                local_dir=destination,
                allow_patterns=record.get("allow_patterns"),
            )
            shutil.rmtree(destination / ".cache", ignore_errors=True)
            if record.get("filename") and record.get("sha256"):
                with (destination / record["filename"]).open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                if digest != record["sha256"]:
                    raise ValueError(f"SHA256 mismatch for {name}")
            if record.get("link"):
                link = ROOT / record["link"]
                if not link.exists():
                    link.symlink_to(destination / record["filename"])

        print(f"{name}: {destination}")


if __name__ == "__main__":
    main()
