"""Export completed evaluation metrics as a compact table."""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/results.csv")
    args = parser.parse_args()
    rows = []
    for path in sorted((ROOT / "outputs").rglob("summary.json")):
        result = json.loads(path.read_text())
        score = result.get("test", result.get("mean"))
        if not score or not all(name in score for name in ("PSNR", "SSIM", "LPIPS")):
            continue
        rows.append(
            [
                str(path.parent.relative_to(ROOT)),
                *[score[name] for name in ("PSNR", "SSIM", "LPIPS")],
            ]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["evaluation", "PSNR", "SSIM", "LPIPS"])
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
