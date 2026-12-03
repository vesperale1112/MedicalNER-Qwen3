"""Continue the authorized run to 504 steps, then evaluate the frozen adapter."""
from __future__ import annotations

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

from build_combined import sha256_file, write_json

RUN = Path(__file__).resolve().parents[1]
DIRECTORY = RUN / "full_evaluation"
TZ = dt.timezone(dt.timedelta(hours=8))


def now():
    return dt.datetime.now(TZ).isoformat()


def status(phase, **values):
    write_json(DIRECTORY / "FULL_WORKFLOW_STATUS.json", {"status": phase, "updated_at": now(), **values})


def inference_is_running():
    path = RUN / "comparison/INFERENCE_PIDS.json"
    if not path.exists():
        return False
    for pid in json.loads(path.read_text()).values():
        try:
            process = psutil.Process(pid)
            if process.status() != psutil.STATUS_ZOMBIE and str(RUN / "scripts/infer_comparison.py") in process.cmdline():
                return True
        except psutil.NoSuchProcess:
            pass
    return False


def main(args):
    lock = (DIRECTORY / "finish_pipeline.lock").open("w")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    authorization = json.loads((DIRECTORY / "CONTINUATION_AUTHORIZATION.json").read_text())
    assert authorization["resume_after_halfway_comparison"] and authorization["continue_to_original_total_steps"] == 504
    contract = json.loads((RUN / "TRAINING_CONTRACT.json").read_text())
    evaluation = json.loads((DIRECTORY / "EVALUATION_CONTRACT.json").read_text())
    assert sha256_file(DIRECTORY / "cases.json") == evaluation["cases_sha256"]
    assert evaluation["origins"] == {"who_icd11": 147, "research_article": 147}
    for split in ("train", "dev"):
        assert sha256_file(RUN / contract[split + "_file"]) == contract[split + "_sha256"]
    assert (RUN / "scripts/run_final_evaluation.py").is_file()
    output = Path(contract["outputs"]) / "qlora_balanced_8k"
    if args.dry_run:
        print(json.dumps({"dry_run": True, "train_status": (RUN / "logs/train.status").read_text().strip(),
                          "halfway_inference_running": inference_is_running(), "target_steps": 504,
                          "final_evaluation": evaluation["origins"], "will_launch": False}), flush=True)
        return
    try:
        if (RUN / "logs/train.status").read_text().strip() != "complete":
            status("waiting_for_halfway_comparison", resume_authorized=True)
            deadline = time.monotonic() + 60 * 60
            while True:
                half = json.loads((RUN / "comparison/WORKFLOW_STATUS.json").read_text())
                if half["status"] == "complete" and not inference_is_running():
                    break
                if half["status"] == "needs_attention":
                    raise RuntimeError("halfway comparison needs attention: " + half.get("error", "unknown"))
                if time.monotonic() > deadline:
                    raise TimeoutError("halfway comparison has not released GPUs within an hour")
                time.sleep(10)
            assert (RUN / "logs/train.status").read_text().strip() == "paused", "a training process may already be active"
            with (RUN / "logs/resume_train.log").open("a", buffering=1) as stream:
                process = subprocess.Popen(["bash", str(RUN / "scripts/resume_after_halfway.sh")], stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                (RUN / "logs/resume_train.pid").write_text(str(process.pid) + "\n")
                status("training_resumed", training_pid=process.pid, resumed_from_step=250, target_steps=504)
                print(now(), "RESUME_STARTED", process.pid, flush=True)
                last_status = time.monotonic()
                while process.poll() is None:
                    if time.monotonic() - last_status > 60:
                        path = output / "trainer_log.jsonl"
                        tail = path.read_text().splitlines()[-1] if path.exists() else ""
                        status("training_resumed", training_pid=process.pid, resumed_from_step=250, target_steps=504, latest_training_log=tail)
                        last_status = time.monotonic()
                    time.sleep(5)
                assert process.wait() == 0, "resumed training exited with an error; see logs/resume_train.log"
        assert (RUN / "logs/train.status").read_text().strip() == "complete"
        state = json.loads((output / "trainer_state.json").read_text())
        assert state["global_step"] == 504
        best = Path(state["best_model_checkpoint"])
        assert sha256_file(best / "adapter_model.safetensors") == sha256_file(output / "adapter_model.safetensors"), "saved final adapter differs from the selected best checkpoint"
        frozen = DIRECTORY / "adapter_final"
        frozen.mkdir(exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            source, target = output / name, frozen / name
            if target.exists():
                assert sha256_file(target) == sha256_file(source), "frozen adapter changed"
            else:
                shutil.copy2(source, target)
        result = {"verified_at": now(), "host": os.uname().nodename, "global_step": state["global_step"],
                  "epoch": state["epoch"], "selected_checkpoint": str(best), "selected_checkpoint_step": int(best.name.split("-")[-1]),
                  "selection_metric": "eval_loss on the balanced development set", "best_eval_loss": state["best_metric"],
                  "output": str(output), "frozen_adapter": str(frozen), "base_model": contract["model"],
                  "adapter_sha256": sha256_file(frozen / "adapter_model.safetensors"),
                  "adapter_config_sha256": sha256_file(frozen / "adapter_config.json"),
                  "training_contract": contract, "external_api_requests": 0,
                  "sanity_scope": "full 294-case inference evaluation replaces an extra two-example generation"}
        write_json(DIRECTORY / "TRAINING_RESULT.json", result)
        status("running_final_inference", global_step=504, selected_checkpoint_step=result["selected_checkpoint_step"], cases=294)
        print(now(), "TRAINING_COMPLETE_START_FINAL_INFERENCE", result["selected_checkpoint_step"], flush=True)
        subprocess.run([sys.executable, str(RUN / "scripts/run_final_evaluation.py")], check=True)
        metrics = json.loads((DIRECTORY / "final_metrics.json").read_text())
        assert metrics["status"] == "complete" and metrics["evaluated_cases"] == 294
        status("complete", global_step=504, evaluated_cases=294, matched_pilot_cases=48, report=str(DIRECTORY / "FINAL_REPORT.html"))
        print(now(), "TRAINING_AND_FINAL_EVALUATION_COMPLETE", flush=True)
    except Exception as error:
        status("needs_attention", error=str(error), error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    main(parser.parse_args())
