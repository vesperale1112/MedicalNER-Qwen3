"""Save a verified full half-run checkpoint, release both GPUs, and compare."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import yaml

from build_combined import sha256_file, write_json

RUN = Path(__file__).resolve().parents[1]
DIRECTORY = RUN / "comparison"
CONTRACT = json.loads((RUN / "TRAINING_CONTRACT.json").read_text())
OUTPUT = Path(CONTRACT["outputs"]) / "qlora_balanced_8k"
TZ = dt.timezone(dt.timedelta(hours=8))
REQUIRED = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state_0.pth", "rng_state_1.pth", "training_args.bin")


def now():
    return dt.datetime.now(TZ).isoformat()


def checkpoint_ready(path, stable_seconds=2):
    try:
        files = [path / name for name in REQUIRED]
        if not all(file.is_file() and file.stat().st_size > 0 for file in files):
            return False
        if time.time() - max(file.stat().st_mtime for file in files) < stable_seconds:
            return False
        state = json.loads((path / "trainer_state.json").read_text())
        return state["global_step"] == int(path.name.split("-")[-1])
    except (OSError, ValueError, KeyError):
        return False


def verified_parent(identity):
    process = psutil.Process(identity["pid"])
    expected = ["bash", str(RUN / "scripts/run_training.sh"), "train"]
    assert process.cmdline() == expected, "training process command changed"
    assert process.uids().real == os.getuid(), "training process owner changed"
    assert abs(process.create_time() - identity["create_time"]) < .01, "training PID was reused"
    return process


def stop_training(identity):
    parent = verified_parent(identity)
    children = parent.children(recursive=True)
    own_tree = [parent, *children]
    assert all(process.uids().real == os.getuid() for process in own_tree)
    records = [{"pid": process.pid, "create_time": process.create_time(), "cmdline": process.cmdline()} for process in own_tree]
    launchers = [process for process in children if any(argument.endswith("/torchrun") for argument in process.cmdline())]
    assert len(launchers) == 1, "expected exactly one training torchrun descendant"
    launchers[0].terminate()
    _, alive = psutil.wait_procs(own_tree, timeout=35)
    for process in alive:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=10)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=10)
    assert not [process.pid for process in alive if process.status() != psutil.STATUS_ZOMBIE], "training descendants still alive"
    # The shell EXIT handler may write 'failed' on SIGTERM. Only set paused after it exited.
    (RUN / "logs/train.status").write_text("paused\n")
    return records


def prepare_resume(checkpoint, terminated):
    step = int(checkpoint.name.split("-")[-1])
    backup = DIRECTORY / f"resume_checkpoint_{step}"
    staging = DIRECTORY / f".resume_checkpoint_{step}.copying"
    assert checkpoint_ready(checkpoint, stable_seconds=0)
    if not backup.exists():
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(checkpoint, staging)
        staging.rename(backup)
    hashes = {name: sha256_file(backup / name) for name in REQUIRED}
    assert hashes == {name: sha256_file(checkpoint / name) for name in REQUIRED}, "checkpoint backup mismatch"
    from safetensors import safe_open
    with safe_open(str(backup / "adapter_model.safetensors"), framework="pt", device="cpu") as tensors:
        assert len(tensors.keys()) > 0
    config = yaml.safe_load((RUN / "configs/train_balanced_8k.yaml").read_text())
    config["resume_from_checkpoint"] = str(backup)
    resume_config = RUN / "configs/resume_after_halfway.yaml"
    resume_config.write_text(yaml.safe_dump(config, sort_keys=False))
    record = {"paused_at": now(), "host": os.uname().nodename, "checkpoint_step": step, "planned_total_steps": 504,
              "original_checkpoint": str(checkpoint), "resume_checkpoint": str(backup), "files_sha256": hashes,
              "resume_config": str(resume_config), "resume_config_sha256": sha256_file(resume_config),
              "terminated_training_processes": terminated,
              "method": "verified completed full checkpoint, graceful SIGTERM of identified own torchrun tree; full optimizer/scheduler/two-rank RNG backup; GPUs released for inference",
              "resume_automatically": False}
    write_json(DIRECTORY / "PAUSE_RECORD.json", record)
    return record


def main(args):
    DIRECTORY.mkdir(exist_ok=True)
    identity_file = DIRECTORY / "TRAINING_PROCESS_IDENTITY.json"
    if not identity_file.exists():
        pid = int((RUN / "logs/train.pid").read_text())
        process = psutil.Process(pid)
        identity = {"pid": pid, "create_time": process.create_time(), "registered_at": now()}
        verified_parent(identity)
        write_json(identity_file, identity)
    identity = json.loads(identity_file.read_text())
    if args.dry_run:
        parent = verified_parent(identity)
        evaluation = json.loads((DIRECTORY / "EVALUATION_CONTRACT.json").read_text())
        assert sha256_file(DIRECTORY / "cases.json") == evaluation["cases_sha256"]
        for split in ("train", "dev"):
            assert sha256_file(RUN / CONTRACT[split + "_file"]) == CONTRACT[split + "_sha256"]
        assert sha256_file(RUN / "configs/train_balanced_8k.yaml") == CONTRACT["config_sha256"]["train_balanced_8k.yaml"]
        baseline = RUN / "baselines/previous_sft_checkpoint750"
        baseline_manifest = json.loads((baseline / "BASELINE_MANIFEST.json").read_text())
        for name, digest in baseline_manifest["files"].items():
            assert sha256_file(baseline / name) == digest, "previous adapter changed"
        ready = [str(path) for path in OUTPUT.glob("checkpoint-*") if checkpoint_ready(path)]
        print(json.dumps({"dry_run": True, "parent": parent.pid, "descendants": [process.pid for process in parent.children(recursive=True)],
                          "ready_checkpoints": ready, "target": args.target, "deadline": args.deadline, "will_signal": False}), flush=True)
        return
    lock = (DIRECTORY / "controller.lock").open("w")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if not (DIRECTORY / "PAUSE_RECORD.json").exists():
            verified_parent(identity)
            deadline = dt.datetime.fromisoformat(args.deadline)
            last_log = 0
            while True:
                checkpoint = OUTPUT / f"checkpoint-{args.target}"
                if checkpoint_ready(checkpoint):
                    break
                if dt.datetime.now(TZ) >= deadline:
                    candidates = [path for path in OUTPUT.glob("checkpoint-*") if checkpoint_ready(path) and int(path.name.split("-")[-1]) <= args.target]
                    assert candidates, "no completed checkpoint by inference deadline"
                    checkpoint = max(candidates, key=lambda path: int(path.name.split("-")[-1]))
                    break
                verified_parent(identity)
                if time.monotonic() - last_log > 60:
                    write_json(DIRECTORY / "WORKFLOW_STATUS.json", {"status": "waiting_for_halfway_checkpoint", "updated_at": now(), "target_step": args.target, "latest_log": (OUTPUT / "trainer_log.jsonl").read_text().splitlines()[-1]})
                    print(now(), "WAITING_FOR_CHECKPOINT", args.target, flush=True)
                    last_log = time.monotonic()
                time.sleep(5)
            print(now(), "VERIFIED_CHECKPOINT_READY", str(checkpoint), flush=True)
            terminated = stop_training(identity)
            record = prepare_resume(checkpoint, terminated)
            print(now(), "PAUSED_AND_BACKED_UP", record["checkpoint_step"], flush=True)
        assert (RUN / "logs/train.status").read_text().strip() == "paused"
        time.sleep(5)
        write_json(DIRECTORY / "WORKFLOW_STATUS.json", {"status": "running_paired_inference", "updated_at": now()})
        subprocess.run([sys.executable, str(RUN / "scripts/run_comparison.py")], check=True)
        report = json.loads((DIRECTORY / "metrics.json").read_text())
        assert report["status"] == "complete"
        write_json(DIRECTORY / "WORKFLOW_STATUS.json", {"status": "complete", "updated_at": now(), "paired_cases": report["paired_cases"], "report": str(DIRECTORY / "REPORT.md"), "training": "paused"})
        print(now(), "PAIRED_COMPARISON_COMPLETE", flush=True)
    except Exception as error:
        write_json(DIRECTORY / "WORKFLOW_STATUS.json", {"status": "needs_attention", "updated_at": now(), "error": str(error), "error_type": type(error).__name__})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=250)
    parser.add_argument("--deadline", default="2026-11-09T19:10:00+08:00")
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())
