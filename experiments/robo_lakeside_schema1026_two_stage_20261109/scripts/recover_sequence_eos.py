"""Uniform CPU replay of archived generations; no new model or API calls."""
from collections import Counter
from copy import deepcopy
import datetime
import json
import subprocess
import sys

from common import RUN, sha, write_json
from semantic.runtime import decode_completion, run_documents


def main():
    from transformers import AutoTokenizer
    base=RUN/'evaluation'
    dest=base/'sequence_eos_recovered'
    dest.mkdir(exist_ok=True)
    assert not list(dest.glob('predictions.shard*.jsonl')), 'Refusing to overwrite a prior recovery'
    training=json.loads((RUN/'TRAINING_RESULTS.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(training['entities']['receipt']['base_model'],local_files_only=True)
    cases={v['id']:v for filename in ['data/evaluation_294.json','manual20/REFERENCES.json'] for v in json.loads((RUN/filename).read_text())}
    counts=Counter()
    class RecordedGenerator:
        receipts={stage:item['receipt'] for stage,item in training.items()}
        def __init__(self,record):
            self.calls={}
            self.case_id=record['id']
            for generation in record['prediction']['generations']:
                self.calls.setdefault((generation['stage'],generation['prompt']),[]).append(deepcopy(generation))
        def generate_many(self,prompts,stage,deadline=None):
            result=[]
            for prompt in prompts:
                available=self.calls.get((stage,prompt),[])
                if not available:
                    counts['unavailable_original_budget_calls']+=1
                    result.append({'completion_text':'','trace':{'complete':False,'eos_observed':False,
                        'deadline_exhausted':True,'error':'not_generated_within_original_batch_budget',
                        'recovery_no_new_generation':True}})
                    continue
                generation=available.pop(0)
                trace=deepcopy(generation['generation_trace'])
                if trace.get('deadline_exhausted') and trace.get('eos_observed'):
                    decoded=decode_completion(tokenizer,trace['generated_token_ids'],max_new_tokens=trace['max_new_tokens'],deadline_exhausted=True)
                    assert decoded['completion_text']==generation['completion_text']
                    assert decoded['trace']['complete'], 'EOS candidate must have only padding after EOS'
                    original_sha=sha(trace)
                    trace.update(decoded['trace'])
                    trace['original_generation_trace_sha256']=original_sha
                    trace['recovery_no_new_generation']=True
                    counts['completed_sequences_misclassified_by_batch_deadline']+=1
                    counts['recovered_'+stage]+=1
                result.append({'completion_text':generation['completion_text'],'trace':trace})
            return result
    source_hashes={}
    for shard in [0,1]:
        src=base/f'predictions.shard{shard}.jsonl'
        data=src.read_bytes();assert data.endswith(b'\n')
        source_hashes[src.name]=sha(data)
        records=[json.loads(line) for line in data.splitlines()]
        with (dest/src.name).open('w') as stream:
            for record in records:
                case=cases[record['id']]
                generator=RecordedGenerator(record)
                output=run_documents([{k:case[k] for k in ['id','text','metadata']}],generator,
                                     variant='full_source',entity_variant='full_source',mode='live')[0]
                affected=any(g['generation_trace'].get('deadline_exhausted') and g['generation_trace'].get('eos_observed') for g in record['prediction']['generations'])
                if not affected:
                    assert output['raw_graph']==record['prediction']['raw_graph']
                    assert output['filtered_graph']==record['prediction']['filtered_graph']
                    for key in ['entity_complete','generation_complete','invalid_entity_attempts','invalid_relation_attempts']:
                        assert output['trace'][key]==record['prediction']['trace'][key], (record['id'],key)
                recovered={**record,'prediction':output,'recovery':{'source_file':src.name,'source_file_sha256':source_hashes[src.name],
                    'original_prediction_sha256':sha(record['prediction']),'only_batch_deadline_eos_classification_corrected':True,
                    'new_model_calls':0,'affected':affected}}
                stream.write(json.dumps(recovered,ensure_ascii=False,allow_nan=False)+'\n')
                counts['documents']+=1
                counts['affected_documents']+=int(affected)
        provenance=json.loads((base/f'provenance.shard{shard}.json').read_text())
        provenance.update(cpu_sequence_eos_replay=True,new_model_calls=0,original_predictions_sha256=source_hashes[src.name],
                          generation_budgets_unchanged=True,missing_original_calls_remain_failures=True)
        write_json(dest/f'provenance.shard{shard}.json',provenance)
    assert counts['documents']==314 and counts['completed_sequences_misclassified_by_batch_deadline']==69
    assert all(sha((base/name).read_bytes())==value for name,value in source_hashes.items())
    audit={'created_at':datetime.datetime.now().astimezone().isoformat(),'counts':dict(counts),'new_model_calls':0,
           'new_external_api_calls':0,'original_predictions_unchanged':True,'source_sha256':source_hashes,
           'policy':'Correct only observed EOS with padding-only suffix after a shared batch deadline. Replay every document under the same parser. No failed missing-EOS sequence is promoted. A relation call absent from the original budget stays failed; no new generation.',
           'tokenizer_eos_id':tokenizer.eos_token_id,'tokenizer_pad_id':tokenizer.pad_token_id,
           'runtime_sha256':sha((RUN/'implementation/agent/semantic/runtime.py').read_bytes())}
    write_json(dest/'RECOVERY_AUDIT.json',audit)
    subprocess.run([sys.executable,str(RUN/'scripts/score_stages.py'),'--directory',str(dest)],check=True)
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':main()
