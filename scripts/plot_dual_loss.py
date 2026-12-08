"""Plot full-training/full-test loss curves from recorded evaluation nodes."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_curves(run):
    run = Path(run)
    curve = json.loads((run / "curve.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x, title in zip(
        axes,
        ["iteration", "training_seconds"],
        ["Training iterations", "Training optimization wall time (s)"],
    ):
        for label in ["train", "test"]:
            ax.plot(
                [v[x] for v in curve],
                [v[label]["loss"] for v in curve],
                marker=".",
                label=label.title() + " loss",
            )
        ax.set(
            xlabel=title, ylabel="Mean reconstruction loss (0.8 L1 + 0.2 (1 - SSIM))"
        )
        ax.grid(alpha=0.25)
        ax.legend()
    cfg = json.loads((run / "config.json").read_text())
    fig.suptitle(
        f"{cfg.get('scene', 'DL3DV-2')} | full train ({curve[-1]['train']['image_count']}) / test ({curve[-1]['test']['image_count']}) | unquantized RGB"
    )
    fig.tight_layout()
    fig.savefig(run / "loss_curves.png", dpi=150)
    plt.close(fig)
    with (run / "loss_curve.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["iteration", "training_seconds", "train_loss", "test_loss"]
        )
        w.writeheader()
        w.writerows(
            dict(
                iteration=v["iteration"],
                training_seconds=v["training_seconds"],
                train_loss=v["train"]["loss"],
                test_loss=v["test"]["loss"],
            )
            for v in curve
        )
