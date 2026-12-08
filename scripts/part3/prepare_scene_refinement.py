"""Prepare a new scene-native refinement run; never overwrite historical files.
Derives camera/pixel mappings from validated restoration inputs. CPU preparation only.
"""

import argparse, datetime, hashlib, json, re, shutil, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, d):
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--prepared", required=True)
    p.add_argument(
        "--results", required=True, help="JSON list of result_run paths in clip order"
    )
    p.add_argument("--base-run", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--baseline")
    p.add_argument("--out-root")
    p.add_argument("--evaluation", required=True)
    a = p.parse_args()
    t = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
    slug = stamp + "_" + a.scene.replace("-", "_") + "_R" + str(a.round)
    out = (
        R / a.out_root
        if a.out_root
        else R / "outputs/runs" / (slug + "_refinement_inputs")
    )
    out.mkdir(parents=True)
    state = dict(
        status="running",
        started_at=datetime.datetime.now().astimezone().isoformat(),
        command=sys.argv,
        purpose="scene-native camera/pixel adaptation and versioned trainer specialization",
        training_executed=False,
    )
    write(out / "run.json", state)
    try:
        base = a.base_run
        baseline = a.baseline or base + "/model"
        ev = a.evaluation
        meta = read(R / baseline / "metadata.json")
        W, H = meta["config"]["width"], meta["config"]["height"]
        real = []
        test = []
        pseudo = []
        trajectories = []
        hashes = {}
        for k in meta["keyframes"]:
            name = k["info"]["name"]
            ip = R / a.data_root / "init_train/images" / name
            assert Image.open(ip).size == (W, H)
            real.append(
                dict(
                    name=name,
                    image=str(ip.relative_to(R)),
                    sha256=sha(ip),
                    K=[[k["f"], 0, (W - 1) / 2], [0, k["f"], (H - 1) / 2], [0, 0, 1]],
                    world_to_camera=k["Rt"],
                    colour_corr=k["colour_corr"],
                )
            )
        for v in read(R / ev / "test_exposure_and_cameras.json"):
            ip = R / a.data_root / "gs_test/images" / v["image_name"]
            assert Image.open(ip).size == (W, H)
            test.append(
                dict(
                    v,
                    name=v["image_name"],
                    image=str(ip.relative_to(R)),
                    sha256=sha(ip),
                )
            )
        assert not {v["name"] for v in real} & {v["name"] for v in test}
        results = read(R / a.results)
        clips = sorted((R / a.prepared).glob("clip[0-9][0-9]"))
        assert len(clips) == len(results) > 0
        (out / "pseudo_rgb").mkdir()
        for ci, (clip, resultname) in enumerate(zip(clips, results), 1):
            res = R / resultname
            assert (
                read(res / "run.json")["status"] == "completed"
                and read(res / "validation.json")["passed"]
            )
            assert (
                Path(read(res / "config.json")["input_run"]).resolve() == clip.resolve()
            )
            cams = read(clip / "cameras.json")["frames"]
            prep = read(clip / "preprocessing.json")
            rw, rh = prep["render_wh"]
            assert len(cams) == 49
            sx, sy = W / rw, H / rh
            S = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
            trajectory = []
            for v in cams:
                i = v["index"]
                K = S @ np.array(v["K_render"])
                np.testing.assert_allclose(K, v["training_K"], atol=1e-4)
                row = dict(
                    name=f"clip{ci:02d}_{i:05d}.png",
                    clip=ci,
                    frame=i,
                    K=K.tolist(),
                    world_to_camera=v["world_to_camera"],
                    colour_corr=v["colour_corr"],
                )
                trajectory.append(row)
                if i in (0, 48):
                    continue
                src = res / "restored_valid_rgb" / f"{i:05d}.png"
                im = Image.open(src).convert("RGB")
                assert im.size == (rw, rh), (src, im.size, (rw, rh))
                dest = out / "pseudo_rgb" / row["name"]
                im.resize((W, H), Image.Resampling.LANCZOS).save(dest)
                pseudo.append(
                    dict(
                        row,
                        image=str(dest.relative_to(R)),
                        sha256=sha(dest),
                        source=str(src.relative_to(R)),
                        source_sha256=sha(src),
                    )
                )
            trajectories.append(trajectory)
            for pth in (
                clip / "cameras.json",
                clip / "preprocessing.json",
                res / "validation.json",
            ):
                hashes[str(pth.relative_to(R))] = sha(pth)
        for rel in [
            baseline + "/metadata.json",
            baseline + "/hierarchy.ply",
            base + "/resolved_options.json",
            ev + "/summary.json",
            ev + "/alignment.json",
            ev + "/test_exposure_and_cameras.json",
        ]:
            hashes[rel] = sha(R / rel)
        manifest = dict(
            scene=a.scene,
            round=a.round,
            baseline=baseline,
            real=real,
            test=test,
            pseudo=pseudo,
            trajectories=trajectories,
            source_hashes=hashes,
            training_size_wh=[W, H],
            endpoints_excluded=True,
            test_alignment=ev + "/alignment.json",
            preprocessing="inverse crop then Pillow LANCZOS to native training size; K pixel-center inverse",
            result_runs=results,
        )
        write(out / "manifest.json", manifest)
        cfg = read(R / "configs/part3_densified_r1_v2.json")
        cfg.update(
            scene=a.scene,
            round=a.round,
            initial_checkpoint=baseline,
            real_count=len(real),
            pseudo_count=len(pseudo),
            test_count=len(test),
            training_size_wh=[W, H],
            training_loss=".5 mean(real)+.5 mean(pseudo)",
            selection="minimum full class-normalized training objective after an actual split; never test selection",
            preprocess=manifest["preprocessing"],
            excluded_pseudo_clips=[],
            evaluation=ev,
        )
        write(out / "config.json", cfg)
        # Specialize immutable copies of the previously checked trainer. Geometry changes are explicit below.
        core = (R / "scripts/part3/templates/core.txt").read_text()
        core = re.sub(
            r"BASE = ROOT / '[^']+'", "BASE = ROOT / " + repr(base), core, count=1
        )
        core = core.replace(
            "R0 = BASE / 'checkpoints/epoch_0300'", "R0 = ROOT / " + repr(baseline)
        )
        core = re.sub(
            r"EVAL = ROOT / '[^']+'", "EVAL = ROOT / " + repr(ev), core, count=1
        )
        dense = (R / "scripts/part3/templates/dense.txt").read_text()
        module = "scene_core_" + slug
        dense = dense.replace(
            "import train_closed_loop as core", "import " + module + " as core"
        )
        nr, nt, npseudo, nc = len(real), len(test), len(pseudo), len(clips)
        for old, new in [
            ("DL3DV-2", a.scene),
            ("real11", f"real{nr}"),
            ("pseudo329", f"pseudo{npseudo}"),
            ("generated329", f"generated{npseudo}"),
            ("test39", f"test{nt}"),
            ("real (11)", f"real ({nr})"),
            ("train (329)", f"train ({npseudo})"),
            ("test (39)", f"test ({nt})"),
            ("train_count=11", f"train_count={nr}"),
            ("test_count=39", f"test_count={nt}"),
            ("11张", f"{nr}张"),
            ("329张", f"{npseudo}张"),
            ("39张", f"{nt}张"),
            ("真实11", f"真实{nr}"),
            ("测试39", f"测试{nt}"),
            ("生成329", f"生成{npseudo}"),
            ("（11步）", f"（{nr}步）"),
            ("clips=7", f"clips={nc}"),
            ("All 7 fixed", f"All {nc} fixed"),
        ]:
            core = core.replace(old, new)
            dense = dense.replace(old, new)
        # Whole-run round label. It does not alter the group-balanced update or density schedule.
        for old, new in [("R1", f"R{a.round}"), ("round=1", f"round={a.round}")]:
            core = core.replace(old, new)
            dense = dense.replace(old, new)
        # Rebind paths after round-label specialization so an R2 source cannot rewrite
        # an R1 parent checkpoint or evaluation directory embedded in a path.
        core = re.sub(
            r"BASE = ROOT / '[^']+'", "BASE = ROOT / " + repr(base), core, count=1
        )
        core = re.sub(
            r"R0 = ROOT / '[^']+'", "R0 = ROOT / " + repr(baseline), core, count=1
        )
        core = re.sub(
            r"EVAL = ROOT / '[^']+'", "EVAL = ROOT / " + repr(ev), core, count=1
        )
        for old, new in [
            ("projection(K,256,256)", f"projection(K,{W},{H})"),
            ("image_height=256,image_width=256", f"image_height={H},image_width={W}"),
            ("tanfovx=256/", f"tanfovx={W}/"),
            ("tanfovy=256/", f"tanfovy={H}/"),
            ("reshape(3,256,256)", f"reshape(3,{H},{W})"),
            ("v.K,256,256,", f"v.K,{W},{H},"),
        ]:
            core = core.replace(old, new)
            dense = dense.replace(old, new)
        core = core.replace(
            "self.output_w,self.output_h=256,256",
            f"self.output_w,self.output_h={W},{H}",
        )
        core = core.replace(
            "sheet.paste(original,(0,j*280+24));sheet.paste(rendered,(256,j*280+24))",
            "sheet.paste(original.resize((256,256)),(0,j*280+24));sheet.paste(rendered.resize((256,256)),(256,j*280+24))",
        )
        core = core.replace(
            "thumbs.append(Image.fromarray(frames[24]))",
            "thumbs.append(Image.fromarray(frames[24]).resize((256,256)))",
        )
        core = core.replace("(256*4,256*2)", f"(256*4,256*{(nc+3)//4})")
        core = core.replace(
            "fixed37900 roots", "adaptive roots; count recorded in run.json"
        ).replace("固定相机/曝光/37900个高斯根节点", "固定相机/曝光；高斯增密统计见运行记录")
        paths = []
        for name, source in [
            (module + ".py", core),
            ("scene_dense_" + slug + ".py", dense),
        ]:
            source = source.replace(
                "ROOT = Path(__file__).resolve().parents[2]",
                "ROOT = Path(" + repr(str(R)) + ")",
            )
            compile(source, name, "exec")
            dest = out / name
            assert not dest.exists()
            dest.write_text(source)
            paths.append(str(dest.relative_to(R)))
        shutil.copy2(__file__, out / "prepare_source.py.snapshot")
        state.update(
            status="completed",
            finished_at=datetime.datetime.now().astimezone().isoformat(),
            wall_seconds=time.perf_counter() - t,
            manifest=str((out / "manifest.json").relative_to(R)),
            config=str((out / "config.json").relative_to(R)),
            trainer=paths[1],
            generated_sources_sha256={p: sha(R / p) for p in paths},
            counts=dict(real=nr, pseudo=npseudo, test=nt),
            training_size_wh=[W, H],
            clips=nc,
            baseline=baseline,
        )
        write(out / "run.json", state)
        print(out.relative_to(R), flush=True)
    except BaseException:
        import traceback

        state.update(status="failed", error=traceback.format_exc())
        write(out / "run.json", state)
        raise


if __name__ == "__main__":
    main()
