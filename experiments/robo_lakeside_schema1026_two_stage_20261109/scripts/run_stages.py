"""Two distinct repository trainers, one per GPU, with real smoke receipts."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import subprocess
import sys
import time

from common import RUN, sha, write_json

OUTPUT = Path('/home/lakeside/Documents/Qwen/outputs') / RUN.name


def status(phase, **extra):
    write_json(RUN/'WORKFLOW_STATUS.json',{'status':phase,'updated_at':datetime.datetime.now().astimezone().isoformat(),**extra})


def launch(stage, gpu, release, smoke):
    item=release['stages'][stage]
    path=RUN/item['smoke_file' if smoke else 'file']
    assert sha(path.read_bytes())==item['smoke_sha256' if smoke else 'sha256']
    output=OUTPUT/('smoke_'+stage if smoke else stage)
    assert not output.exists() or not any(output.iterdir()),'Refusing to overwrite stage output: '+str(output)
    command=[sys.executable,str(RUN/'implementation/agent/semantic/train.py'),'--data',str(path),'--data-sha256',sha(path.read_bytes()),'--stage',stage,
             '--base-model','/home/lakeside/Documents/Qwen/models/Qwen3-8B','--output-dir',str(output),'--epochs','3',
             '--learning-rate','0.00005','--batch-size','1','--gradient-accumulation','1' if smoke else '16',
             '--lora-rank','16','--lora-alpha','32','--dropout','0.05','--max-length','8192','--logging-steps','1','--quantization-bit','4','--liger-kernel']
    if smoke:command.extend(['--max-steps','2','--smoke-only'])
    environment=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(RUN/'implementation/agent'),OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false')
    log=(RUN/'logs'/('smoke_' if smoke else 'train_')/ (stage+'.log'))
    log.parent.mkdir(parents=True,exist_ok=True)
    stream=log.open('a',buffering=1)
    process=subprocess.Popen(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'logs'/('smoke_' if smoke else 'train_')/(stage+'.process.json'),{'pid':process.pid,'command':command,'output':str(output)})
    return process,stream,output


def await_stages(jobs, phase):
    previous=0
    while any(job[0].poll() is None for job in jobs.values()):
        failed={stage:job[0].poll() for stage,job in jobs.items() if job[0].poll() not in (None,0)}
        if failed:raise RuntimeError(phase+' trainer failed: '+str(failed))
        if time.monotonic()-previous>60:
            progress={}
            for stage,job in jobs.items():
                p=job[2]/'progress.json'
                progress[stage]=json.loads(p.read_text()) if p.exists() else {'status':'preparing model/data'}
            status(phase,stages=progress)
            previous=time.monotonic()
        time.sleep(5)
    for stage,(process,stream,output) in jobs.items():
        stream.close()
        assert process.wait()==0,stage+' trainer failed'
        receipt=json.loads((output/'training_manifest.json').read_text())
        assert receipt['completed'] and receipt['stage']==stage
        assert receipt['saved_weights_bitwise_verified']
        if phase=='training_separate_stages':
            assert receipt['smoke_only'] is False
            assert receipt['observed_exposure']['min_visits']>=3


def main():
    lock=(RUN/'workflow.lock').open('w');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        release=json.loads((RUN/'STAGE_RELEASE.json').read_text())
        assert release['token_length_audit_passed'] and release['targets_truncated']==0
        for item in release['stages'].values():assert item['who']==item['articles']
        for smoke,phase in [(True,'smoke_testing_separate_stages'),(False,'training_separate_stages')]:
            jobs={stage:launch(stage,index,release,smoke) for index,stage in enumerate(['entities','relations'])}
            await_stages(jobs,phase)
        from kg_agent.choice_backend import adapter_files_digest
        receipts={}
        for stage in ['entities','relations']:
            output=OUTPUT/stage
            receipt=json.loads((output/'training_manifest.json').read_text())
            assert receipt['adapter_files_sha256']==adapter_files_digest(output)
            receipts[stage]={'adapter':str(output),'receipt':receipt,'weights_sha256':sha((output/'adapter_model.safetensors').read_bytes())}
        assert receipts['entities']['weights_sha256']!=receipts['relations']['weights_sha256']
        write_json(RUN/'TRAINING_RESULTS.json',receipts)
        status('training_complete_starting_evaluation',adapters={stage:value['adapter'] for stage,value in receipts.items()})
        subprocess.run([sys.executable,str(RUN/'scripts/run_evaluation.py')],check=True)
        status('complete',report=str(RUN/'evaluation/REPORT.html'))
    except Exception as error:
        status('needs_attention',error_type=type(error).__name__,error=str(error))
        raise


if __name__=='__main__':main()
