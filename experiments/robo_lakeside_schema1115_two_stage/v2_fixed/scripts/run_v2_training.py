"""Smoke-test and launch v2_fixed BF16 LoRA two-stage training in parallel across GPU 0 & GPU 1."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

V2_ROOT = Path(__file__).resolve().parents[1]
EXP1115 = V2_ROOT.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_ROOT / "implementation/agent"
if not AGENT.exists():
    AGENT = EXP1115.parents[1] / "agent"
DATA_DIR = V2_ROOT / "data"
OUT = WORKSPACE / "outputs/robo_lakeside_schema1115_two_stage_v2_fixed"
STATUS = V2_ROOT / "logs/training_status.json"
MODEL = WORKSPACE / "models/Qwen3-8B"
TRITON_CACHE = WORKSPACE / ".cache/triton"
STAGES = ("entities", "relations")
# Put shorter entities on GPU 0 (desktop overhead ~460MB), longer relations on GPU 1 (24.0GB free)
STAGE_GPU = {"entities": "0", "relations": "1"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_stage(manifest: dict, stage: str, smoke: bool, epochs: int) -> dict:
    folder = OUT / (f"smoke_{stage}" if smoke else stage)
    receipt = read_json(folder / "training_manifest.json")
    item = manifest["stages"][stage]
    expected_sha = item["smoke_sha256"] if smoke else item["sha256"]
    if (
        not receipt.get("completed")
        or not receipt.get("saved_weights_bitwise_verified")
        or receipt.get("stage") != stage
        or receipt.get("smoke_only") != smoke
        or receipt.get("ontology_sha256") != manifest["ontology_sha256"]
        or receipt.get("data_sha256") != expected_sha
    ):
        raise ValueError(f"Training receipt verification failed for {stage} (smoke={smoke})")
    if not smoke and (receipt["observed_exposure"]["min_visits"] < epochs or receipt["dataset"]["rows"] != item["rows"]):
        raise ValueError(f"Formal {stage} run did not cover every row {epochs} times")

    ckpts = []
    for ckpt in sorted(folder.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        w = ckpt / "adapter_model.safetensors"
        m = ckpt / "training_manifest.json"
        if w.exists() and m.exists():
            rm = read_json(m)
            ckpts.append({
                "name": ckpt.name,
                "path": str(ckpt),
                "step": rm.get("global_step"),
                "epoch": rm.get("checkpoint_epoch"),
                "weights_sha256": sha256_file(w),
            })

    return {
        "output": str(folder),
        "receipt": str(folder / "training_manifest.json"),
        "weights_sha256": sha256_file(folder / "adapter_model.safetensors"),
        "global_step": receipt["global_step"],
        "metrics": receipt["metrics"],
        "checkpoints": ckpts,
    }


def launch_pair(manifest: dict, smoke: bool, args) -> dict:
    phase = "smoke" if smoke else "training"
    jobs, logs = {}, {}
    TRITON_CACHE.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        item = manifest["stages"][stage]
        data_file = DATA_DIR / (item["smoke_file"] if smoke else item["file"])
        data_sha = item["smoke_sha256"] if smoke else item["sha256"]
        out_dir = OUT / (f"smoke_{stage}" if smoke else stage)
        cmd = [
            sys.executable,
            str(AGENT / "semantic/train.py"),
            "--stage", stage,
            "--data", str(data_file),
            "--data-sha256", data_sha,
            "--base-model", str(MODEL),
            "--output-dir", str(out_dir),
            "--quantization-bit", str(args.quantization_bit),
            "--epochs", str(args.epochs),
            "--learning-rate", str(args.learning_rate),
            "--batch-size", "1",
            "--gradient-accumulation", "1" if smoke else str(args.gradient_accumulation),
            "--lora-rank", "16",
            "--lora-alpha", "32",
            "--dropout", "0.05",
            "--warmup-ratio", "0.05",
            "--weight-decay", "0.01",
            "--max-length", str(manifest["cutoff_len"]),
            "--logging-steps", "1" if smoke else "10",
            "--no-group-by-length",
            "--liger-kernel",
        ]
        if smoke:
            cmd.extend(["--smoke-only", "--max-steps", "2"])

        log_path = OUT / f"{phase}_{stage}.log"
        logs[stage] = log_path
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=STAGE_GPU[stage],
            PYTHONPATH=str(AGENT),
            PYTORCH_ALLOC_CONF="expandable_segments:True",
            TRITON_CACHE_DIR=str(TRITON_CACHE),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_DISABLE_TELEMETRY="1",
            WANDB_MODE="disabled",
            OMP_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
            PYTHONUNBUFFERED="1",
        )
        with log_path.open("w", encoding="utf-8") as log:
            jobs[stage] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"[{phase}] launched {stage} on GPU {STAGE_GPU[stage]} (pid {jobs[stage].pid})", flush=True)

    results = {}
    while True:
        for stage, job in jobs.items():
            rc = job.poll()
            if rc == 0 and stage not in results:
                results[stage] = verify_stage(manifest, stage, smoke, args.epochs)
                print(f"[{phase}] {stage} verified at step {results[stage]['global_step']}", flush=True)
        state = {stage: {"pid": job.pid, "exit_code": job.poll(), "log": str(logs[stage])} for stage, job in jobs.items()}
        write_json(STATUS, {"status": phase, "stages": state, "verified": results, "updated_unix": time.time()})
        if all(job.poll() is not None for job in jobs.values()):
            if len(results) != len(STAGES):
                raise RuntimeError(f"{phase} failed! Check logs in {OUT}: {state}")
            return results
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantization-bit", type=int, choices=(0, 4), default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    manifest = read_json(DATA_DIR / "STAGE_RELEASE.json")
    for stage, item in manifest["stages"].items():
        if sha256_file(DATA_DIR / item["file"]) != item["sha256"]:
            raise ValueError(f"Data SHA mismatch for {stage}")
        if sha256_file(DATA_DIR / item["smoke_file"]) != item["smoke_sha256"]:
            raise ValueError(f"Smoke SHA mismatch for {stage}")

    OUT.mkdir(parents=True, exist_ok=True)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with (V2_ROOT / "logs/training.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        smoke_res = None
        if not args.skip_smoke:
            smoke_res = launch_pair(manifest, True, args)
        if args.smoke_only:
            write_json(STATUS, {"status": "smoke_complete", "smoke": smoke_res, "updated_unix": time.time()})
            print("Smoke test passed cleanly for both stages in BF16!", flush=True)
            return
        train_res = launch_pair(manifest, False, args)
        if train_res["entities"]["weights_sha256"] == train_res["relations"]["weights_sha256"]:
            raise ValueError("Entities and relations saved identical weights")
        write_json(STATUS, {"status": "complete", "smoke": smoke_res, "stages": train_res, "updated_unix": time.time()})
        print("Formal v2_fixed training COMPLETE and verified!", flush=True)


if __name__ == "__main__":
    main()
