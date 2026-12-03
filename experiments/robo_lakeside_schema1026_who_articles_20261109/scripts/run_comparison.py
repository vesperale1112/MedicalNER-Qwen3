"""Run the two offline inference workers concurrently after GPU release."""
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
    directory = RUN / "comparison"
    pause = json.loads((directory / "PAUSE_RECORD.json").read_text())
    assert (RUN / "logs/train.status").read_text().strip() == "paused"
    models = [("previous_sft750", "0", RUN / "baselines/previous_sft_checkpoint750"), ("new_halfway", "1", Path(pause["resume_checkpoint"]))]
    processes, streams = {}, []
    for label, gpu, adapter in models:
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FORCE_TORCHRUN="0", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", PYTHONUNBUFFERED="1")
        log = (RUN / "logs" / ("compare_" + label + ".log")).open("a", buffering=1)
        streams.append(log)
        processes[label] = subprocess.Popen([sys.executable, str(RUN / "scripts/infer_comparison.py"), "--label", label, "--adapter", str(adapter)], env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(directory / "INFERENCE_PIDS.json", {label: process.pid for label, process in processes.items()})
    started, last_score = time.monotonic(), 0
    while any(process.poll() is None for process in processes.values()):
        if time.monotonic() - started > 45 * 60:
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
        if time.monotonic() - last_score > 90:
            subprocess.run([sys.executable, str(RUN / "scripts/score_comparison.py")], check=False)
            last_score = time.monotonic()
        time.sleep(5)
    for stream in streams:
        stream.close()
    subprocess.run([sys.executable, str(RUN / "scripts/score_comparison.py")], check=True)
    codes = {label: process.wait() for label, process in processes.items()}
    write_json(directory / "INFERENCE_EXIT_CODES.json", codes)
    if any(code != 0 for code in codes.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
