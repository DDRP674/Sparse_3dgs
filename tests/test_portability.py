"""Regression checks for portable data paths, frozen plans and runtime source generation."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PortableSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "project"
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns("__pycache__"))
        self.environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    def tearDown(self):
        self.directory.cleanup()

    def command(self, *arguments):
        result = subprocess.run(
            [sys.executable, *map(str, arguments)],
            cwd=self.root,
            env=self.environment,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_data_preparation_is_relocatable_and_keeps_test_images_separate(self):
        raw = self.root / "datasets/smoke"
        raw.mkdir(parents=True)
        names = [
            "frame_00000.png",
            "frame_00001.png",
            "frame_00002.png",
            "frame_00003.png",
        ]
        for name in names:
            Image.new("RGB", (24, 24), (30, 80, 120)).save(raw / name)
        split = {
            "train_images": names[1:],
            "test_images": names[:1],
            "sparse_train_images": names[1:3],
        }
        write(self.root / "configs/splits/smoke.json", split)
        write(
            self.root / "smoke.json",
            {
                "scene": "Smoke",
                "slug": "smoke",
                "raw_source": "datasets/smoke",
                "prepared_scene": "data/prepared/part1_B_v2/Smoke",
                "image_size_wh": [16, 16],
            },
        )
        self.command("scripts/prepare_data.py", "--config", "smoke.json")
        prepared = self.root / "data/prepared/part1_B_v2/Smoke"
        self.assertEqual(len(list((prepared / "init_train/images").glob("*.png"))), 3)
        self.assertEqual(len(list((prepared / "gs_test/images").glob("*.png"))), 1)
        with Image.open(prepared / "init_train/images" / names[1]) as image:
            self.assertEqual(image.size, (16, 16))
        self.assertTrue((self.root / "data/Smoke/images" / names[0]).is_symlink())

    def test_all_four_archived_paths_align_to_a_new_training_coordinate_frame(self):
        sys.path.insert(0, str(self.root / "scripts/part3"))
        spec = importlib.util.spec_from_file_location(
            "portable_part3", self.root / "scripts/part3/run_part3.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.path.insert(0, str(self.root / "scripts"))
        for slug in ("dl3dv2", "re10k1", "waymo405841", "bonsai"):
            config = json.loads(
                (self.root / "configs/scenes" / f"{slug}.json").read_text()
            )
            archived = json.loads((self.root / config["sampling_plan"]).read_text())
            keys = []
            angle = 0.3
            rotation = np.array(
                [
                    [np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1],
                ]
            )
            for row in archived["training_cameras"]:
                world_to_camera = np.array(row["world_to_camera"], dtype=float)
                camera_to_world = np.linalg.inv(world_to_camera)
                camera_to_world[:3, :3] = rotation @ camera_to_world[:3, :3]
                camera_to_world[:3, 3] = 2.5 * rotation @ camera_to_world[
                    :3, 3
                ] + np.array([1.0, -2.0, 3.0])
                keys.append(
                    {
                        "info": {"name": row["name"]},
                        "Rt": np.linalg.inv(camera_to_world).tolist(),
                    }
                )
            checkpoint = self.root / "fake_model" / slug
            write(checkpoint / "metadata.json", {"keyframes": keys})
            module.ROOT = self.root
            module.R0 = checkpoint
            module.SCENE = config["scene"]
            destination = self.root / "aligned" / slug
            module.linear_plan(destination, config)
            plan = json.loads((destination / "sampling_plan.json").read_text())
            self.assertEqual(len(plan["clips"]), len(archived["clips"]))
            for clip in plan["clips"]:
                poses = np.array(clip["camera_to_world"])
                self.assertEqual(poses.shape, (49, 4, 4))
                self.assertTrue(np.isfinite(poses).all())
            alignment = json.loads(
                (destination / "training_alignment.json").read_text()
            )
            self.assertAlmostEqual(alignment["scale"], 2.5, places=5)
            np.testing.assert_allclose(alignment["rotation"], rotation, atol=1e-6)
            self.assertFalse(alignment["test_rgb_used"])

    def test_native_refinement_generator_writes_compilable_local_modules(self):
        prepared = self.root / "data/prepared/part1_B_v2/Smoke"
        train_names = ["a.png", "b.png", "c.png"]
        for group, names in (("init_train", train_names), ("gs_test", ["t.png"])):
            directory = prepared / group / "images"
            directory.mkdir(parents=True)
            for name in names:
                Image.new("RGB", (16, 16), "gray").save(directory / name)
        base = self.root / "outputs/part2/smoke/sparse/train"
        keys = []
        for i, name in enumerate(train_names):
            pose = np.eye(4)
            pose[0, 3] = -i
            keys.append(
                {
                    "info": {"name": name},
                    "Rt": pose.tolist(),
                    "f": 20.0,
                    "colour_corr": np.eye(3, 4).tolist(),
                }
            )
        write(
            base / "model/metadata.json",
            {"config": {"width": 16, "height": 16}, "keyframes": keys},
        )
        (base / "model/hierarchy.ply").write_text("test fixture")
        write(base / "resolved_options.json", {})
        evaluation = self.root / "outputs/part2/smoke/sparse/eval"
        write(evaluation / "summary.json", {})
        write(evaluation / "alignment.json", {})
        write(
            evaluation / "test_exposure_and_cameras.json",
            [
                {
                    "image_name": "t.png",
                    "K": [[20, 0, 7.5], [0, 20, 7.5], [0, 0, 1]],
                    "world_to_camera": np.eye(4).tolist(),
                    "colour_corr": np.eye(3, 4).tolist(),
                }
            ],
        )
        clip = self.root / "fixture_inputs/clip01"
        clip.mkdir(parents=True)
        k = [[600, 0, 239.5], [0, 600, 239.5], [0, 0, 1]]
        frames = [
            {
                "index": i,
                "K_render": k,
                "training_K": [[20, 0, 7.5], [0, 20, 7.5], [0, 0, 1]],
                "world_to_camera": np.eye(4).tolist(),
                "colour_corr": np.eye(3, 4).tolist(),
            }
            for i in range(49)
        ]
        write(clip / "cameras.json", {"frames": frames})
        write(clip / "preprocessing.json", {"render_wh": [480, 480]})
        result = self.root / "fixture_result"
        images = result / "restored_valid_rgb"
        images.mkdir(parents=True)
        image = Image.new("RGB", (480, 480), "gray")
        for i in range(49):
            image.save(images / f"{i:05d}.png")
        write(result / "run.json", {"status": "completed"})
        write(result / "validation.json", {"passed": True})
        write(result / "config.json", {"input_run": str(clip)})
        write(self.root / "results.json", ["fixture_result"])
        self.command(
            "scripts/part3/prepare_scene_refinement.py",
            "--scene",
            "Smoke",
            "--base-run",
            "outputs/part2/smoke/sparse/train",
            "--data-root",
            str(prepared),
            "--round",
            "1",
            "--prepared",
            "fixture_inputs",
            "--results",
            "results.json",
            "--evaluation",
            "outputs/part2/smoke/sparse/eval",
            "--out-root",
            "generated",
        )
        state = json.loads((self.root / "generated/run.json").read_text())
        self.assertEqual(state["counts"], {"real": 3, "pseudo": 47, "test": 1})
        self.assertTrue(state["trainer"].startswith("generated/"))
        for name in state["generated_sources_sha256"]:
            compile((self.root / name).read_text(), name, "exec")


if __name__ == "__main__":
    unittest.main()
