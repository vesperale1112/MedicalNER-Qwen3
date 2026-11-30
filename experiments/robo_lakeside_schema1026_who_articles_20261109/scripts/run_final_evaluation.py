"""Two independent GPU workers for all 294 frozen held-out examples."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from build_combined import write_json

RUN = Path(__file__).resolve().parents[1]


def main():
    directory = RUN / "full_evaluation"
    training = json.loads((directory / "TRAINING_RESULT.json").read_text())
    assert training["global_step"] == 504
    assert (RUN / "logs/train.status").read_text().strip() == "complete"
    processes, streams = {}, []
    for shard in (0, 1):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), FORCE_TORCHRUN="0", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", PYTHONUNBUFFERED="1")
        stream = (RUN / "logs" / f"infer_final_shard{shard}.log").open("a", buffering=1)
        streams.append(stream)
        processes[shard] = subprocess.Popen([sys.executable, str(RUN / "scripts/infer_final.py"), "--adapter", training["frozen_adapter"], "--shard", str(shard)],
                                             env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(directory / "FINAL_INFERENCE_PIDS.json", {str(shard): process.pid for shard, process in processes.items()})
    started, last_score = time.monotonic(), 0
    while any(process.poll() is None for process in processes.values()):
        if time.monotonic() - started > 90 * 60:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            break
        if time.monotonic() - last_score > 180:
            subprocess.run([sys.executable, str(RUN / "scripts/score_final.py")], check=False)
            last_score = time.monotonic()
        time.sleep(5)
    for stream in streams:
        stream.close()
    codes = {str(shard): process.wait() for shard, process in processes.items()}
    write_json(directory / "FINAL_INFERENCE_EXIT_CODES.json", codes)
    subprocess.run([sys.executable, str(RUN / "scripts/score_final.py")], check=True)
    assert all(code == 0 for code in codes.values()), "final inference worker failed"
    metrics = json.loads((directory / "final_metrics.json").read_text())
    assert metrics["status"] == "complete", "final inference has missing cases"


if __name__ == "__main__":
    main()
