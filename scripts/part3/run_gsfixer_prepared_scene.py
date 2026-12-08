"""Stage pinned official demo, validate input, optionally run on a configured server.
No downloads, dependency installs or model inference during --prepare-only.
"""

import argparse, datetime, hashlib, json, os, pathlib, platform, shutil, subprocess, sys, time, traceback
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _replace_one_block(source, start, end, replacement):
    assert source.count(start) == 1, (start, source.count(start))
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[:begin] + replacement + source[finish:]


def patch_external_caption_source(source):
    """Replace BLIP construction and generation with an audited prompt file."""
    source = _replace_one_block(
        source,
        "    caption_processor = AutoProcessor.from_pretrained(blip_path)",
        "    scheduler =",
        "    # Caption supplied by a separately completed VLM stage.\n",
    )
    source = _replace_one_block(
        source,
        "        if i == sample_frames - 1:",
        "        img = img.resize((width, height))",
        '        if i == sample_frames - 1:\n            prompt = open(os.environ["GSFIXER_EXTERNAL_PROMPT_FILE"]).read().strip()\n            if not prompt:\n                raise ValueError("empty external prompt")\n            \n',
    )
    return source


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-run", type=pathlib.Path, required=True)
    p.add_argument("--repo", type=pathlib.Path)
    p.add_argument("--base-model")
    p.add_argument("--gsfixer")
    p.add_argument("--dino")
    p.add_argument("--vggt")
    p.add_argument("--blip")
    p.add_argument("--prompt-file", type=pathlib.Path)
    p.add_argument("--output-parent", type=pathlib.Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--reuse-weight-record", type=pathlib.Path)
    a = p.parse_args()
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
    out = (ROOT / a.output_parent if a.output_parent else ROOT / "outputs/runs") / (
        stamp + "_part3_server_" + ("preflight" if a.prepare_only else "inference")
    )
    out.mkdir(parents=True)
    start = time.perf_counter()
    state = dict(
        run_id=out.name,
        status="running",
        started_at=datetime.datetime.now().astimezone().isoformat(),
        command=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        inference_executed=False,
        training_executed=False,
        stages_seconds={},
    )
    write(out / "run.json", state)
    shutil.copy2(__file__, out / "runner.py.snapshot")
    try:
        inp = a.input_run.resolve()
        files = sorted((inp / "input_sequence").glob("*.png"))
        assert [f.name for f in files] == [
            f"{i:05d}.png" for i in range(49)
        ], "Require exactly49 ordered PNGs"
        for f in files:
            assert Image.open(f).size == (720, 480), f
        assert json.loads((inp / "validation.json").read_text())["passed"]
        prep = json.loads((inp / "preprocessing.json").read_text())
        assert len(prep["crop_xyxy"]) == 4
        assert 0 <= prep["crop_xyxy"][0] < prep["crop_xyxy"][2] <= 720
        assert 0 <= prep["crop_xyxy"][1] < prep["crop_xyxy"][3] <= 480
        external_prompt = a.prompt_file.resolve() if a.prompt_file else None
        if external_prompt:
            assert external_prompt.is_file(), external_prompt
            prompt_text = external_prompt.read_text().strip()
            assert prompt_text and len(prompt_text.split()) <= 120
            shutil.copy2(external_prompt, out / "external_prompt.txt")
        manifest = {
            str(f): digest(f)
            for f in files + [inp / "preprocessing.json", inp / "cameras.json"]
        }
        if external_prompt:
            manifest[str(external_prompt)] = digest(external_prompt)
        write(out / "inputs.json", manifest)
        source = ROOT / "scripts/part3/gsfixer_demo.py"
        assert (
            digest(source)
            == "6f7563b91b9cbd064e46f1c0b85cd59d6ed193ab3e04b443ec245c7b59f67719"
        )
        s = source.read_text()
        if external_prompt:
            s = patch_external_caption_source(s)
        # Preserve weight dtype/values while avoiding FP32 model allocation and host-side duplicates.
        s = s.replace(
            "CogVideoXCrossTransformer3DModel.from_pretrained(transformer_path)",
            "CogVideoXCrossTransformer3DModel.from_pretrained(transformer_path, torch_dtype=weight_dtype, low_cpu_mem_usage=True)",
        )
        s = s.replace(
            'model_name, \n        subfolder="vae"',
            'model_name, \n        subfolder="vae", torch_dtype=weight_dtype, low_cpu_mem_usage=True',
        )
        s = s.replace(
            'model_name, subfolder="text_encoder", torch_dtype=weight_dtype',
            'model_name, subfolder="text_encoder", torch_dtype=weight_dtype, low_cpu_mem_usage=True',
        )
        s = s.replace(
            "image_encoder = AutoModel.from_pretrained(dinov2_path)",
            'image_encoder = AutoModel.from_pretrained(dinov2_path, low_cpu_mem_usage=True, device_map={"": device})',
        )
        s = s.replace(
            "    vggt = VGGT()",
            "    with accelerate.init_empty_weights():\n        vggt = VGGT()",
        )
        s = s.replace(
            "vggt.load_state_dict(torch.load(vggt_path))",
            'vggt.load_state_dict(__import__("safetensors.torch", fromlist=["load_file"]).load_file(vggt_path, device=device), strict=True, assign=True)',
        )
        s = s.replace(
            "blip_path, torch_dtype=torch.float16",
            'blip_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map={"": device}',
        )
        # CPU offload would move the 14GiB DiT back into host RAM before VAE decode.
        # Drop finished networks instead, and persist final latents before decoding.
        s = s.replace(
            "    pipeline.enable_model_cpu_offload()",
            "    pipeline.enable_model_cpu_offload()\n    del transformer, text_encoder, vae\n    _install_decode_guard(pipeline)",
        )
        released = (
            "image_encoder, vggt"
            if external_prompt
            else "image_encoder, vggt, captioner, caption_processor"
        )
        s = s.replace(
            "        sample = pipeline(",
            f"        del {released}\n        import gc\n        gc.collect()\n        torch.cuda.empty_cache()\n        sample = pipeline(",
            1,
        )
        if not external_prompt:
            override = "            prompt = 'statue of liberty in front of the new york state supreme court."
            lines = s.splitlines()
            assert sum(line.startswith(override) for line in lines) == 1
            s = (
                "\n".join(line for line in lines if not line.startswith(override))
                + "\n"
            )
        # Keep official inference behavior; instrument non-overlapping synchronized wall stages.
        s = s.replace(
            "    transformer = CogVideoXCrossTransformer3DModel.from_pretrained",
            "    _mark('model_loading')\n    transformer = CogVideoXCrossTransformer3DModel.from_pretrained",
            1,
        )
        s = s.replace(
            "    images_root = args.images_root",
            "    _mark('reference_preprocessing_caption')\n    images_root = args.images_root",
            1,
        )
        s = s.replace(
            "    vggt_images = load_and_preprocess_images",
            "    _mark('reference_features')\n    vggt_images = load_and_preprocess_images",
            1,
        )
        s = s.replace(
            "        sample = pipeline(",
            "        _mark('prompt_encoding_vae_encoding_and_denoising')\n        sample = pipeline(",
            1,
        )
        s = s.replace(
            "    scene_name = images_root.split",
            "    _mark('write_output_images')\n    scene_name = images_root.split",
            1,
        )
        s = s.replace(
            '    print(f"finish scene {scene_name}")',
            '    _mark(None)\n    print(f"finish scene {scene_name}")',
            1,
        )
        if not external_prompt:
            s = s.replace(
                "            prompt = generated_text + refine_prompt",
                "            prompt = generated_text + refine_prompt\n            open(os.environ['GSFIXER_PROMPT_FILE'], 'w').write(prompt)",
                1,
            )
        helper = """
import time as _time
import gc as _gc
import types as _types
def _install_decode_guard(pipe):
    original_decode = pipe.decode_latents
    def guarded_decode(self, latents):
        _mark('latent_checkpoint_and_model_release')
        torch.cuda.synchronize()
        destination = os.path.join(os.path.dirname(os.environ['GSFIXER_TIMING_FILE']), 'final_latents.pt')
        torch.save(dict(latents=latents.detach().cpu(), boundary='after50 denoising steps and temporal trim, before VAE scaling/decode', vae_scaling_factor_image=self.vae_scaling_factor_image), destination+'.tmp')
        os.replace(destination+'.tmp', destination)
        print('FINAL_LATENTS_SAVED', flush=True)
        self.remove_all_hooks()
        self.transformer = None
        self.text_encoder = None
        _gc.collect()
        torch.cuda.empty_cache()
        self.vae.to(device=latents.device)
        print('DECODING_WITH_VAE_ONLY', flush=True)
        _mark('vae_decode_and_RGB_conversion')
        return original_decode(latents)
    pipe.decode_latents = _types.MethodType(guarded_decode, pipe)
_timing = {}; _active = None; _last = None
def _mark(name):
    global _active, _last
    torch.cuda.synchronize()
    tick = _time.perf_counter()
    if _active is not None: _timing[_active] = tick - _last
    _active, _last = name, tick
    with open(os.environ['GSFIXER_TIMING_FILE'], 'w') as f:
        json.dump(dict(stages_seconds=_timing, active=name, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), timing_scope='synchronized process wallclock; decode merged with diffusion; not GPU event timing'), f, indent=2)
    print('STAGE:', name or 'completed', flush=True)
"""
        s = s.replace(
            'if __name__ == "__main__":', helper + '\nif __name__ == "__main__":'
        )
        compile(s, "patched_demo.py", "exec")
        (out / "patched_demo.py").write_text(s)
        write(
            out / "config.json",
            dict(
                input_run=str(inp),
                frames=49,
                width=720,
                height=480,
                steps=50,
                cfg=6.0,
                seed=43,
                dtype="BF16",
                scheduler="DDIM",
                loading_policy="BF16 during DiT/VAE/T5 load, low_cpu_mem_usage=True; DINO and VGGT on GPU; BLIP loaded only in legacy caption mode; same pretrained values, no quantization; release reference encoders before diffusion; persist final latents and remove DiT/T5 before VAE decode",
                caption=(
                    "Qwen3-VL external prompt; BLIP not loaded"
                    if external_prompt
                    else "BLIP2 caption on final real reference plus official quality suffix; hardcoded statue removed"
                ),
                external_prompt=None if not external_prompt else str(external_prompt),
                external_prompt_sha256=(
                    None if not external_prompt else digest(external_prompt)
                ),
                crop_xyxy=prep["crop_xyxy"],
                padding=prep["padding_mode"],
                weights={
                    k: getattr(a, k)
                    for k in ["base_model", "gsfixer", "dino", "vggt", "blip"]
                },
            ),
        )
        state["stages_seconds"]["input_and_script_preflight"] = (
            time.perf_counter() - start
        )
        if a.prepare_only:
            state["status"] = "prepared_not_executed"
            state["limitations"] = (
                "No pretrained model or server dependencies loaded. Actual GPU compatibility and quality remain unverified."
            )
            return
        assert a.repo and all(
            getattr(a, k) for k in ["base_model", "gsfixer", "dino", "vggt", "blip"]
        ), "Supply repo and all five local weight paths"
        repo = a.repo.resolve()
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        assert (
            commit == "19e0216934b60cb167a3ddb3c16ba1b95fe68ff4"
        ), "Unexpected GSFixer revision"
        weights = {}
        prior = {}
        prior_time = None
        if a.reuse_weight_record:
            prior = json.loads(a.reuse_weight_record.read_text())
            prior_run = json.loads(
                (a.reuse_weight_record.parent / "run.json").read_text()
            )
            assert prior_run["status"] == "completed"
            prior_time = datetime.datetime.fromisoformat(
                prior_run["started_at"]
            ).timestamp()
        verification = []
        for k in ["base_model", "gsfixer", "dino", "vggt", "blip"]:
            path = pathlib.Path(getattr(a, k)).resolve()
            assert path.exists(), path
            weight_files = [
                f
                for f in (sorted(path.rglob("*")) if path.is_dir() else [path])
                if f.is_file()
            ]
            hashes = {}
            if prior:
                assert pathlib.Path(prior[k]["path"]).resolve() == path
            for f in weight_files:
                name = str(f.relative_to(path)) if path.is_dir() else f.name
                stat = f.stat()
                if prior and name in prior[k]["sha256"] and stat.st_mtime <= prior_time:
                    value = prior[k]["sha256"][name]
                    method = "reuse hash from completed run; file mtime predates original verification"
                else:
                    value = digest(f)
                    method = "fresh SHA256"
                    if prior and name in prior[k]["sha256"]:
                        assert value == prior[k]["sha256"][name]
                hashes[name] = value
                verification.append(
                    dict(
                        path=str(f),
                        bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        method=method,
                    )
                )
            if prior:
                assert set(hashes) == set(prior[k]["sha256"])
            weights[k] = dict(path=str(path), sha256=hashes)
        write(
            out / "weight_verification.json",
            dict(
                prior_record=str(a.reuse_weight_record) if prior else None,
                files=verification,
                no_new_weights=True,
            ),
        )
        write(out / "weights.json", weights)
        state["repo_commit"] = commit
        state["hardware"] = subprocess.check_output(["nvidia-smi"], text=True)
        (out / "pip_freeze.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )
        # Original demo imports siblings relative to its own location; reproduce those search paths.
        demos = list(repo.rglob("inference_gs_restoration_demo.py"))
        assert len(demos) == 1, "Locate official inference_demo.py unambiguously"
        d = demos[0].parent
        env = os.environ.copy()
        env["PYTHONPATH"] = (
            os.pathsep.join(
                map(
                    str,
                    [
                        d,
                        d.parent,
                        d.parent.parent,
                        repo,
                        repo / "Restoration",
                        repo / "Restoration/vggt",
                    ],
                )
            )
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )
        env["GSFIXER_TIMING_FILE"] = str(out / "model_timings.json")
        env["GSFIXER_PROMPT_FILE"] = str(out / "prompt.txt")
        env["PYTHONUNBUFFERED"] = "1"
        if external_prompt:
            env["GSFIXER_EXTERNAL_PROMPT_FILE"] = str(external_prompt)
        cmd = [
            sys.executable,
            str(out / "patched_demo.py"),
            "--model_name",
            str(pathlib.Path(a.base_model).resolve()),
            "--transformer_path",
            str(pathlib.Path(a.gsfixer).resolve()),
            "--dinov2_ckpt",
            str(pathlib.Path(a.dino).resolve()),
            "--vggt_ckpt",
            str(pathlib.Path(a.vggt).resolve()),
            "--blip_path",
            str(pathlib.Path(a.blip).resolve()),
            "--images_root",
            str(inp / "input_sequence"),
            "--outpath",
            str(out / "generated"),
            "--device",
            "cuda:0",
        ]
        write(out / "command.json", cmd)
        state["inference_executed"] = True
        write(out / "run.json", state)
        tick = time.perf_counter()
        with (out / "inference.log").open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=repo / "Restoration",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = proc.wait()
        state["stages_seconds"]["model_subprocess_including_imports"] = (
            time.perf_counter() - tick
        )
        assert code == 0, f"Inference exit{code}; see inference.log"
        tick = time.perf_counter()
        fixed = out / "generated/input_sequence/fixed"
        assert sorted(f.name for f in fixed.glob("*.png")) == [f.name for f in files]
        cropdir = out / "restored_valid_rgb"
        cropdir.mkdir()
        import numpy as np
        import imageio.v2 as imageio
        import imageio_ffmpeg
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        restored = []
        before = []
        for src in files:
            im = Image.open(fixed / src.name).convert("RGB")
            assert im.size == (720, 480)
            im.crop(tuple(prep["crop_xyxy"])).save(cropdir / src.name)
            restored.append(np.array(im.crop(tuple(prep["crop_xyxy"]))))
            before.append(np.array(Image.open(src).crop(tuple(prep["crop_xyxy"]))))
        for name, seq in [("before", before), ("restored", restored)]:
            with imageio.get_writer(
                str(out / (name + ".mp4")), fps=12, codec="libx264", macro_block_size=1
            ) as w:
                for im in seq:
                    w.append_data(im)
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-y",
                    "-i",
                    str(out / (name + ".mp4")),
                    "-an",
                    "-c:v",
                    "libvpx-vp9",
                    "-crf",
                    "25",
                    "-b:v",
                    "0",
                    str(out / (name + ".webm")),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        fig, axs = plt.subplots(2, 5, figsize=(15, 6))
        for j, i in enumerate([0, 12, 24, 36, 48]):
            for row, seq in enumerate([before, restored]):
                axs[row, j].imshow(seq[i])
                axs[row, j].set_title(f'{"Input" if row==0 else "Restored"} / {i:05d}')
                axs[row, j].axis("off")
        fig.tight_layout()
        fig.savefig(out / "comparison.png", dpi=150)
        plt.close(fig)
        (out / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><h1>GSFixer首段修复检查</h1><p>输入与修复结果；非真实新视角GT，不计算伪造PSNR。</p>'
            + "".join(
                f'<h2>{label}</h2><video controls loop muted width="480"><source src="{name}.webm" type="video/webm"><source src="{name}.mp4" type="video/mp4"></video>'
                for name, label in [("before", "修复前"), ("restored", "修复后")]
            )
            + '<p>00/48输入为真实参考，其余为地图渲染；两行对照不是GT评价。</p><img src="comparison.png" style="max-width:100%">'
        )
        assert all(digest(pathlib.Path(f)) == h for f, h in manifest.items())
        state["stages_seconds"]["crop_video_comparison_and_validation"] = (
            time.perf_counter() - tick
        )
        state["status"] = "completed"
        write(
            out / "validation.json",
            dict(
                passed=True,
                frames=49,
                input_unchanged=True,
                crop_wh=[
                    prep["crop_xyxy"][2] - prep["crop_xyxy"][0],
                    prep["crop_xyxy"][3] - prep["crop_xyxy"][1],
                ],
                map_updates=False,
                ground_truth_metrics="not applicable: no novel-viewGT",
            ),
        )
    except BaseException:
        state["status"] = "failed_or_interrupted"
        state["error"] = traceback.format_exc()
        raise
    finally:
        state["wall_seconds"] = time.perf_counter() - start
        state["finished_at"] = datetime.datetime.now().astimezone().isoformat()
        state["unallocated_seconds"] = state["wall_seconds"] - sum(
            state["stages_seconds"].values()
        )
        state["stage_percent"] = {
            k: v / state["wall_seconds"] * 100
            for k, v in state["stages_seconds"].items()
        }
        write(out / "run.json", state)
        print(out)


if __name__ == "__main__":
    main()
