"""Start two GPU workers only after both non-smoke training receipts passed."""
import os
import subprocess
import sys
import time
import json

from common import RUN, write_json


def main():
    results=json.loads((RUN/'TRAINING_RESULTS.json').read_text())
    assert all(item['receipt']['completed'] and item['receipt']['smoke_only'] is False for item in results.values())
    processes={};streams=[]
    for shard in [0,1]:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(shard))
        stream=(RUN/'logs'/f'evaluation_shard{shard}.log').open('a',buffering=1);streams.append(stream)
        processes[shard]=subprocess.Popen([sys.executable,str(RUN/'scripts/infer_stages.py'),'--shard',str(shard)],env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'evaluation/PROCESSES.json',{str(shard):process.pid for shard,process in processes.items()})
    last_score=0
    while any(process.poll() is None for process in processes.values()):
        if time.monotonic()-last_score>180:
            subprocess.run([sys.executable,str(RUN/'scripts/score_stages.py')],check=False)
            last_score=time.monotonic()
        time.sleep(5)
    codes={str(shard):process.wait() for shard,process in processes.items()}
    for stream in streams:stream.close()
    write_json(RUN/'evaluation/EXIT_CODES.json',codes)
    subprocess.run([sys.executable,str(RUN/'scripts/score_stages.py')],check=True)
    assert all(code==0 for code in codes.values()),'Evaluation worker failed'
    metrics=json.loads((RUN/'evaluation/metrics.json').read_text());assert metrics['status']=='complete'


if __name__=='__main__':main()
