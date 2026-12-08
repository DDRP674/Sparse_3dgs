"""Train a refinement round with geometry, HAD or VLM reliability masks."""

import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

from common import resource_snapshot, write_json, read_json, split_source_manifest

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--reliability", choices=["geometry", "had", "vlm"], default="geometry"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    source = read_json(args.inputs / "manifest.json")
    scene = source["scene"]
    pointer = out / "status.json"
    state = {
        "scene": scene,
        "method": args.reliability,
        "round": source["round"],
        "status": "running",
        "run": str(out),
        "pid": os.getpid(),
    }

    def save(stage, **fields):
        state.update(stage=stage, updated_at=time.time(), **fields)
        write_json(out / "run.json", state)
        write_json(pointer, state)
        print(stage, fields, flush=True)

    try:
        while True:
            resources = resource_snapshot()
            save("waiting_for_resources", **resources)
            if (
                resources["free_gpu_mib"]
                >= (30 if scene == "Waymo-405841" else 16) * 1024
                and resources["available_host_gib"]
                >= (8 if scene == "Waymo-405841" else 6)
                and resources["disk_free_gib"] >= 3.5
            ):
                break
            time.sleep(30)

        import numpy as np
        from PIL import Image
        import torch

        trainer_path = ROOT / read_json(args.inputs / "run.json")["trainer"]
        sys.path.insert(0, str(trainer_path.parent))
        native = importlib.import_module(trainer_path.stem)
        from build_reliable_manifest import build, sha
        from reliable_pseudo import masked_l1_ssim

        combined = dict(source, pseudo=[])
        summaries = []
        for clip, result in enumerate(source["result_runs"], 1):
            save("geometry_filter", clip=clip)
            clip_out = out / f"clip{clip:02d}"
            clip_out.mkdir(exist_ok=args.resume)
            manifest = clip_out / "source.json"
            write_json(
                manifest,
                split_source_manifest(
                    source, clip, source["round"], source["baseline"]
                ),
            )
            result = ROOT / result
            assert read_json(result / "validation.json")["passed"]
            if not (args.resume and (clip_out / "filtered/manifest.json").is_file()):
                if args.reliability == "geometry":
                    build(
                        manifest,
                        args.prepared / f"clip{clip:02d}",
                        result,
                        clip_out / "filtered",
                        native=native,
                    )
                else:
                    scoring = clip_out / "scoring"
                    if args.reliability == "had":
                        python = os.environ.get("PROJECT4_HAD_PYTHON", sys.executable)
                        command = [
                            python,
                            str(ROOT / "scripts/part3/run_had_scoring.py"),
                            "--source-manifest",
                            str(manifest),
                            "--input-run",
                            str(args.prepared / f"clip{clip:02d}"),
                            "--result-run",
                            str(result),
                            "--out",
                            str(scoring),
                        ]
                        subprocess.run(command, cwd=ROOT, check=True)
                        from build_had_manifest import build_had_manifest

                        build_had_manifest(
                            manifest, scoring, clip_out / "filtered", threshold=0.9
                        )
                    else:
                        python = os.environ.get("PROJECT4_VLM_PYTHON")
                        if not python:
                            raise ValueError(
                                "Set PROJECT4_VLM_PYTHON to the Qwen3-VL environment Python"
                            )
                        command = [
                            python,
                            str(ROOT / "scripts/part3/run_qwen3vl.py"),
                            "reliability",
                            "--model",
                            str(ROOT / "weights/qwen3vl"),
                            "--source-manifest",
                            str(manifest),
                            "--input-run",
                            str(args.prepared / f"clip{clip:02d}"),
                            "--result-run",
                            str(result),
                            "--out",
                            str(scoring),
                        ]
                        subprocess.run(command, cwd=ROOT, check=True)
                        from build_vlm_only_manifest import build_vlm_only_manifest

                        build_vlm_only_manifest(
                            manifest, scoring / "decisions.json", clip_out / "filtered"
                        )

            filtered = read_json(clip_out / "filtered/manifest.json")
            combined["pseudo"].extend(filtered["pseudo"])
            summaries.append(filtered["reliability"])
            torch.cuda.empty_cache()

        combined["reliability"] = {
            "method": args.reliability,
            "candidate_count": len(source["pseudo"]),
            "retained_count": len(combined["pseudo"]),
            "clips": summaries,
        }
        assert combined["pseudo"]
        manifest = out / "manifest.json"
        write_json(manifest, combined)

        class MaskedTrainer(native.DenseTrainer):
            def __init__(self, options):
                super().__init__(options)
                self.masks = {}
                for view in self.groups["pseudo"]:
                    path = ROOT / view.row["mask"]
                    assert sha(path) == view.row["mask_sha256"]
                    with Image.open(path) as image:
                        mask = np.array(image.convert("L")) > 0
                    assert mask.shape == tuple(view.target.shape[-2:]) and mask.any()
                    self.masks[id(view.target)] = (
                        torch.from_numpy(mask).unsqueeze(0).to(view.target.device)
                    )
                self.state.update(
                    method=args.reliability,
                    loss="equal real/pseudo class weighting; reliability-masked pseudo L1/SSIM",
                    pseudo_candidates=len(source["pseudo"]),
                    pseudo_retained=len(self.masks),
                )
                self.flush()

            def loss(self, pred, target):
                mask = self.masks.get(id(target))
                return (
                    masked_l1_ssim(pred, target, mask)
                    if mask is not None
                    else super().loss(pred, target)
                )

        save(
            "training",
            retained=len(combined["pseudo"]),
            training_run=str(out / "training"),
        )
        options = argparse.Namespace(
            manifest=manifest,
            config=args.inputs / "config.json",
            out=out / "training",
            steps=10000,
            resume=None,
            preflight_only=False,
        )
        previous = out / "training/run.json"
        if args.resume and previous.is_file():
            prior = read_json(previous)
            candidate = (
                ROOT / prior["latest_checkpoint"]
                if prior.get("latest_checkpoint")
                else None
            )
            if (
                candidate
                and (candidate / "resume.pt").is_file()
                and read_json(candidate / "validation.json")["passed"]
            ):
                recovery = out / "recovery" / str(time.time_ns())
                recovery.parent.mkdir(exist_ok=True)
                relative_checkpoint = candidate.relative_to(out / "training")
                (out / "training").rename(recovery)
                options.resume = recovery / relative_checkpoint
        trainer = MaskedTrainer(options)
        trainer.run()
        assert trainer.state["final_delivery_complete"]
        save(
            "completed",
            status="completed",
            selected_checkpoint=trainer.state["selected_checkpoint"],
        )
    except BaseException as exc:
        save("failed", status="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
