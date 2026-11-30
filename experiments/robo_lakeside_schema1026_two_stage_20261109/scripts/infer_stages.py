"""Run repository entity -> predicted-entity-conditioned relation inference."""
import argparse
import json
import os
from pathlib import Path
import time

from common import RUN, sha, write_json
from semantic.runtime import SemanticGenerator, run_documents


def read_complete(path):
    return [json.loads(line) for line in path.read_bytes().split(b'\n')[:-1] if line.strip()] if path.exists() else []


def main(args):
    result=json.loads((RUN/'TRAINING_RESULTS.json').read_text())
    dev=json.loads((RUN/'data/evaluation_294.json').read_text())
    manual=json.loads((RUN/'manual20/REFERENCES.json').read_text())
    cases=[{**case,'population':'manual20'} for case in manual]+[{**case,'population':'development294'} for case in dev]
    batch_size=4
    batches=[cases[index:index+batch_size] for index in range(0,len(cases),batch_size)][args.shard::2]
    assigned={case['id'] for batch in batches for case in batch}
    directory=RUN/'evaluation';directory.mkdir(exist_ok=True)
    path=directory/f'predictions.shard{args.shard}.jsonl'
    previous=read_complete(path);completed={record['id'] for record in previous}
    assert len(completed)==len(previous) and completed<=assigned
    if completed==assigned:return
    generator=SemanticGenerator('/home/lakeside/Documents/Qwen/models/Qwen3-8B',result['entities']['adapter'],result['relations']['adapter'],
                                max_input_tokens=8192,max_new_tokens=4096,batch_size=batch_size)
    provenance={'shard':args.shard,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                'protocol':'semantic-text-v1','adapters':{stage:{'path':item['adapter'],'weights_sha256':item['weights_sha256']} for stage,item in result.items()},
                'development_sha256':sha((RUN/'data/evaluation_294.json').read_bytes()),'manual_reference_sha256':sha((RUN/'manual20/REFERENCES.json').read_bytes()),
                'input_budget':8192,'max_new_tokens_per_stage':4096,'batch_size':batch_size,'max_batch_seconds_both_stages':240,
                'gold_passed_to_runtime':False,'relation_inputs':'actual predicted and source-grounded entity-stage table',
                'weight_verification':generator.weight_verification}
    write_json(directory/f'provenance.shard{args.shard}.json',provenance)
    with path.open('a',buffering=1) as stream:
        for batch in batches:
            if all(case['id'] in completed for case in batch):continue
            documents=[{key:case[key] for key in ('id','text','metadata')} for case in batch]
            tick=time.monotonic()
            predictions=run_documents(documents,generator,variant='full_source',entity_variant='full_source',mode='live',deadline=tick+240)
            assert [item['id'] for item in predictions]==[case['id'] for case in batch]
            for case,prediction in zip(batch,predictions):
                if case['id'] in completed:continue
                record={'id':case['id'],'population':case['population'],'source_type':case['source_type'],
                        'prediction':prediction,'batch_seconds':time.monotonic()-tick,
                        'adapter_weights_sha256':{stage:item['weights_sha256'] for stage,item in result.items()}}
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                completed.add(case['id'])
            stream.flush();os.fsync(stream.fileno())
            print(json.dumps({'shard':args.shard,'completed':len(completed),'total':len(assigned),'batch_seconds':round(time.monotonic()-tick,2)}),flush=True)
    write_json(directory/f'complete.shard{args.shard}.json',{'completed':len(completed),'expected':len(assigned),'provenance':provenance})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=[0,1],required=True)
    main(parser.parse_args())
