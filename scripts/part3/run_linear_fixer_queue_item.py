"""One resumable, validated restoration item; never starts map optimization."""

import argparse, json, subprocess, sys, hashlib, datetime, shutil, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid(result, inp, prompt=None):
    try:
        assert read(result / "run.json")["status"] == "completed"
        assert read(result / "validation.json")["passed"]
        config = read(result / "config.json")
        assert config["input_run"] == str(inp)
        if prompt is not None:
            assert config["external_prompt"] == str(prompt.resolve())
            assert config["external_prompt_sha256"] == sha(prompt)
        assert len(list((result / "restored_valid_rgb").glob("*.png"))) == 49
        assert (result / "restored.webm").stat().st_size > 0
        for name, digest in read(result / "inputs.json").items():
            with Path(name).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
        return True
    except (OSError, ValueError, KeyError, AssertionError):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-run", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt-file")
    a = p.parse_args()
    inp = (ROOT / a.input_run).resolve()
    record = ROOT / a.result
    out = Path(a.out)
    prompt = None if not a.prompt_file else Path(a.prompt_file).resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out / "runner.py.snapshot")
    if record.exists():
        result = ROOT / read(record)["result_run"]
        assert valid(
            result, inp, prompt
        ), "Existing result failed integrity checks; do not overwrite"
        print("REUSED", result, flush=True)
        return
    cfg = read(ROOT / "configs/weights.json")
    cmd = [
        sys.executable,
        str(ROOT / "scripts/part3/run_gsfixer_prepared_scene.py"),
        "--input-run",
        str(inp),
        "--repo",
        str(ROOT / "third_party/GSFixer"),
    ]
    inference_root = Path(
        os.environ.get("PART3_INFERENCE_ROOT", str(ROOT / "outputs/restorations"))
    )
    for candidate in sorted(inference_root.glob("*_part3_server_inference")):
        if (
            (candidate / "run.json").exists()
            and read(candidate / "run.json").get("status") == "completed"
            and (candidate / "weights.json").exists()
        ):
            cmd.extend(["--reuse-weight-record", str(candidate / "weights.json")])
            break
    for k, v in cfg["weights"].items():
        cmd.extend(["--" + k.replace("_", "-"), str(ROOT / v)])
    if prompt is not None:
        cmd.extend(["--prompt-file", str(prompt)])
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    inference_root = Path(
        os.environ.get("PART3_INFERENCE_ROOT", str(ROOT / "outputs/restorations"))
    )
    inference_root.mkdir(parents=True, exist_ok=True)
    cmd.extend(["--output-parent", str(inference_root)])
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    before = set(inference_root.glob("*_part3_server_inference"))
    code = subprocess.call(cmd, cwd=ROOT)
    if code:
        return code if code > 0 else 128 - code
    matches = [
        r
        for r in set(inference_root.glob("*_part3_server_inference")) - before
        if (r / "config.json").exists()
        and read(r / "config.json").get("input_run") == str(inp)
    ]
    assert len(matches) == 1, matches
    result = matches[0]
    assert valid(result, inp, prompt), "Completed output validation failed"
    record.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        status="completed",
        input_run=a.input_run,
        result_run=str(result.relative_to(ROOT)),
        prompt_file=None if prompt is None else str(prompt),
        prompt_sha256=None if prompt is None else sha(prompt),
        training_executed=False,
        verified_at=datetime.datetime.now().astimezone().isoformat(),
    )
    temp = record.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(record)
    print("VERIFIED", result, flush=True)


if __name__ == "__main__":
    sys.exit(main())
