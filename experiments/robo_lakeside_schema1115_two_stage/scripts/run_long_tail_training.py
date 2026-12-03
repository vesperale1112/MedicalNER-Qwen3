"""Smoke-test both adapters, train independently on two GPUs, and verify receipts."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from build_release import RELEASE, STAGES, checked, read_json, write_json
from long_tail_candidates import WORK


OUT = RELEASE.parents[2] / "outputs" / (RELEASE.name + "_long_tail")
STATUS = WORK / "training_status.json"


def progress(data):
    pending = STATUS.with_suffix(".tmp")
    write_json(pending, {**data, "updated_unix": time.time()})
    pending.replace(STATUS)


def verify(manifest, stage, smoke):
    folder = OUT / (f"smoke_{stage}" if smoke else stage)
    receipt = read_json(folder / "training_manifest.json")
    item = manifest["stages"][stage]
    if (not receipt["completed"] or not receipt["saved_weights_bitwise_verified"] or receipt["stage"] != stage
            or receipt["smoke_only"] != smoke or receipt["ontology_sha256"] != manifest["ontology_sha256"]
            or receipt["data_sha256"] != item["smoke_sha256" if smoke else "sha256"]):
        raise ValueError(f"Training receipt did not match the audited {stage} release")
    if not smoke and (receipt["observed_exposure"]["min_visits"] < 3 or receipt["dataset"]["rows"] != item["rows"]):
        raise ValueError(f"Formal {stage} training did not cover every row three times")
    weights = folder / "adapter_model.safetensors"
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"output": str(folder), "receipt": str(folder / "training_manifest.json"),
            "weights_sha256": digest, "global_step": receipt["global_step"], "metrics": receipt["metrics"]}


def run_pair(manifest, smoke):
    phase = "smoke" if smoke else "training"
    jobs, logs = {}, {}
    for gpu, stage in enumerate(STAGES):
        command = [sys.executable, str(RELEASE / "scripts/train_stage.py"), stage, "--long-tail"]
        if smoke:
            command.append("--smoke")
        logs[stage] = OUT / f"{phase}_{stage}.log"
        settings = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
                        PYTHONUNBUFFERED="1")
        with logs[stage].open("x", encoding="utf-8") as log:
            jobs[stage] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=settings)
    print(f"{phase} started: " + ", ".join(f"{stage} pid {job.pid}" for stage, job in jobs.items()), flush=True)
    results = {}
    while True:
        for stage, job in jobs.items():
            if job.poll() == 0 and stage not in results:
                results[stage] = verify(manifest, stage, smoke)
                print(f"{phase} {stage} verified at step {results[stage]['global_step']}", flush=True)
        state = {stage: dict(pid=job.pid, exit_code=job.poll(), log=str(logs[stage])) for stage, job in jobs.items()}
        progress(dict(status=phase, stages=state, verified=results))
        if all(job.poll() is not None for job in jobs.values()):
            if len(results) != len(STAGES):
                raise RuntimeError(f"{phase} exited with failures; see {OUT}")
            return results
        time.sleep(5)


def main():
    phase = "checking"
    manifest = read_json(WORK / "balanced/STAGE_RELEASE.json")
    for item in manifest["stages"].values():
        checked(WORK / "balanced" / item["file"], item["sha256"])
        checked(WORK / "balanced" / item["smoke_file"], item["smoke_sha256"])
    OUT.mkdir(parents=True, exist_ok=True)
    with (WORK / "training.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(OUT.iterdir()):
            raise FileExistsError(f"Training output already exists: {OUT}")
        try:
            phase = "smoke"
            smoke = run_pair(manifest, True)
            phase = "training"
            stages = run_pair(manifest, False)
            if stages["entities"]["weights_sha256"] == stages["relations"]["weights_sha256"]:
                raise ValueError("The two stages saved identical weights")
            progress(dict(status="complete", smoke=smoke, stages=stages))
        except Exception as exc:
            progress(dict(status="failed", phase=phase, error=str(exc), output=str(OUT)))
            raise


if __name__ == "__main__":
    main()
