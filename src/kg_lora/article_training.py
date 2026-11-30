"""Export reviewed article graphs in the previous output-only ShareGPT format."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .article_cleaning import (
    CLEAN_RUN, REFERENCE_DEV, REFERENCE_TRAIN, TRAIN_DIR, graph_errors, normalized,
)
from .article_extraction import ROOT, fingerprint, now, unpacked, write_json
from .extraction_schema import EXTRACTION_SCHEMA_VERSION, EXTRACTION_SYSTEM_PROMPT, SCHEMA_SOURCE_SHA256


_OLD_CONTRACT = "8. Return strict JSON with exactly entities and relations at the top level."
if EXTRACTION_SYSTEM_PROMPT.count(_OLD_CONTRACT) != 1:
    raise ValueError("training wrapper contract no longer matches the extraction prompt")
TRAIN_SYSTEM = EXTRACTION_SYSTEM_PROMPT.replace(
    _OLD_CONTRACT,
    "8. Return exactly one <output>...</output> block. Inside it, use strict JSON with exactly entities and relations at the top level.",
) + """

Research article input: clinical names, property values and relationship evidence
must be exact spans of the abstract. Bibliographic metadata can provide only an
Evidence node's name/DOI. Do not expand clinical abbreviations from an article title.
Omit uncertain/negated claims. Preserve distinct doses and populations. Emit no
reasoning, Markdown or text outside the single <output> block.
"""


def training_row(article: dict, graph: dict) -> dict:
    user = """Read the following research article abstract and extract all explicitly supported
medical entities, properties and allowed relations using the supplied ontology.
Return only one <output>...</output> block containing the complete graph JSON.

Bibliographic metadata:
""" + json.dumps({"title":article["title"],"DOI":article["doi"]},ensure_ascii=False) + "\n\nAbstract:\n" + article["abstract"]
    target = "<output>\n" + json.dumps(graph,ensure_ascii=False,separators=(",",":"),allow_nan=False) + "\n</output>"
    return {"messages":[{"role":"system","content":TRAIN_SYSTEM},
                        {"role":"user","content":user},{"role":"assistant","content":target}]}


def identity_keys(article: dict) -> set[str]:
    """Connect duplicate papers/trial registrations before allocating splits."""
    keys={"abstract:"+hashlib.sha256(normalized(article['abstract']).encode()).hexdigest()}
    doi=re.sub(r'^https?://(?:dx\.)?doi\.org/|^doi:\s*','',article.get('doi','').strip(),flags=re.I).strip().rstrip('.').casefold()
    if doi:keys.add('doi:'+doi)
    title=normalized(article.get('title',''))
    if len(title)>=20:keys.add('title:'+title)
    for identifier in re.findall(r'\b(?:NCT\d{8}|ISRCTN\d{8})\b',article['abstract'],re.I):
        keys.add('trial:'+identifier.upper())
    return keys


def split_groups(records: list[dict], dev_fraction: float = 0.1, seed: int = 42) -> tuple[dict[int,str],dict]:
    parents=list(range(len(records)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    owners={}
    for i,record in enumerate(records):
        for key in sorted(identity_keys(record['article'])):
            if key in owners:
                a,b=root(i),root(owners[key]);parents[max(a,b)]=min(a,b)
            else:owners[key]=i
    groups={}
    for i in range(len(records)):groups.setdefault(root(i),[]).append(i)
    ordered=sorted(groups.values(),key=lambda members:min(records[i]['article_index'] for i in members))
    random.Random(seed).shuffle(ordered)
    target=max(1,round(len(records)*dev_fraction)) if len(ordered)>1 else 0
    dev_groups=[];dev_rows=0
    for members in ordered:
        if dev_rows<target and len(dev_groups)<len(ordered)-1:
            dev_groups.append(members);dev_rows+=len(members)
    dev_indices={i for members in dev_groups for i in members}
    assignments={record['article_index']:('dev' if i in dev_indices else 'train') for i,record in enumerate(records)}
    group_ids={}
    for members in groups.values():
        identifier='article-group-'+str(min(records[i]['article_index'] for i in members))
        for i in members:group_ids[records[i]['article_index']]=identifier
    train_keys,dev_keys=set(),set()
    for i,record in enumerate(records):
        (dev_keys if i in dev_indices else train_keys).update(identity_keys(record['article']))
    leakage=sorted(train_keys & dev_keys)
    if leakage:raise ValueError('paper/trial identity leakage between train and dev')
    return assignments,{'seed':seed,'requested_dev_fraction':dev_fraction,'group_count':len(groups),
        'dev_groups':len(dev_groups),'train_groups':len(groups)-len(dev_groups),
        'largest_group_records':max(map(len,groups.values()),default=0),'shared_identity_keys':leakage,
        'group_ids':group_ids}


def write_rows(path: Path, records: list[dict]) -> None:
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as handle:
        handle.write('[\n')
        for i,record in enumerate(records):
            if i:handle.write(',\n')
            handle.write(json.dumps(record['row'],ensure_ascii=False,indent=2,allow_nan=False))
        handle.write('\n]\n')
    tmp.replace(path)


def token_lengths(tokenizer, row: dict) -> tuple[int,int,int]:
    messages=row['messages']
    # Recent transformers may return a BatchEncoding from tokenize=True. Count
    # input_ids explicitly instead of accidentally counting dictionary keys.
    full=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
    prompt=tokenizer.apply_chat_template(messages[:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    count=lambda text:len(tokenizer(text,add_special_tokens=False,truncation=False)['input_ids'])
    return count(full),count(prompt),count(messages[-1]['content'])


def build(args) -> None:
    from transformers import AutoTokenizer
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect('file:'+str(args.run_dir/'cleaning.sqlite3')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    cleaning_contract=json.loads(db.execute("SELECT value FROM metadata WHERE key='contract'").fetchone()[0])
    status_counts=dict(db.execute('SELECT status,COUNT(*) FROM jobs GROUP BY status'))
    if status_counts.get('reviewing',0):raise ValueError('wait for the active semantic review to finish before exporting')
    tokenizer=AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True,trust_remote_code=False)
    candidates=[];excluded=[];operations=Counter();labels=Counter();relations=Counter();sample_changes=[];all_lengths=[]
    cleaned_path=args.run_dir/'cleaned_graphs.jsonl.gz'
    audit_path=args.run_dir/'cleaning_audit.jsonl.gz'
    review_path=args.run_dir/'manual_review_queue.jsonl.gz'
    with gzip.open(cleaned_path,'wt',encoding='utf-8') as cleaned,gzip.open(audit_path,'wt',encoding='utf-8') as audit,gzip.open(review_path,'wt',encoding='utf-8') as review:
        for row in db.execute('SELECT * FROM jobs ORDER BY article_index'):
            article=unpacked(row['article']);local=unpacked(row['local_audit']);semantic=unpacked(row['review']) if row['review'] else None
            actions=local+(semantic.get('post_review_deterministic_audit',[]) if semantic else [])
            operations.update(action['kind'] for action in actions)
            if semantic:operations.update('semantic:'+op['op']+':'+op.get('reason','') for op in semantic['patch']['operations'])
            audit_record={'article_index':row['article_index'],'source_status':row['source_status'],'status':row['status'],
                'original_graph_sha256':row['original_graph_sha256'],'local_edits':local,'semantic_review':semantic,
                'final_errors':json.loads(row['final_errors'] or '[]')}
            audit.write(json.dumps(audit_record,ensure_ascii=False,separators=(',',':'))+'\n')
            if row['status']!='reviewed':
                reason={'article_index':row['article_index'],'status':row['status'],'errors':json.loads(row['final_errors'] or row['local_errors'] or '[]')}
                excluded.append(reason)
                review.write(json.dumps({**reason,'title':article['title'],'abstract':article['abstract'],
                    'candidate_graph':unpacked(row['final_graph'] or row['base_graph']) if row['final_graph'] or row['base_graph'] else None},ensure_ascii=False,separators=(',',':'))+'\n')
                continue
            graph=unpacked(row['final_graph']);errors=graph_errors(graph,article)
            if errors:raise ValueError(f"reviewed graph {row['article_index']} failed final validation: {errors}")
            # Additional deterministic invariants: a clean export must not
            # contain exact duplicate nodes, duplicate edges, or self loops.
            entities=[(e['label'],normalized(e['name']),fingerprint(e['properties'])) for e in graph['entities']]
            if len(set(entities))!=len(entities):raise ValueError('duplicate entities survived cleaning')
            if len({fingerprint(e) for e in graph['relations']})!=len(graph['relations']):raise ValueError('duplicate relations survived cleaning')
            sft=training_row(article,graph)
            full,prompt,target=token_lengths(tokenizer,sft);all_lengths.append(full)
            cleaned.write(json.dumps({'article_index':row['article_index'],'schema_version':EXTRACTION_SCHEMA_VERSION,
                'model':'deepseek-flash','title':article['title'],'doi':article['doi'],'source':article['source'],
                'source_disease_codes':article.get('disease_codes',[]),'abstract':article['abstract'],'graph':graph,
                'cleaning':{'source_status':row['source_status'],'semantic_reviewed':True,
                'training_eligible':full<=args.cutoff_len,'total_training_tokens':full,
                'original_graph_sha256':row['original_graph_sha256'],'merge_with_existing_data':False}},
                ensure_ascii=False,separators=(',',':'))+'\n')
            if full>args.cutoff_len:
                reason={'article_index':row['article_index'],'status':'excluded_cutoff','total_tokens':full,'cutoff_len':args.cutoff_len}
                excluded.append(reason);review.write(json.dumps({**reason,'title':article['title']},ensure_ascii=False)+'\n');continue
            if '<think>' in sft['messages'][-1]['content'] or not sft['messages'][-1]['content'].endswith('</output>'):
                raise ValueError('output-only training wrapper is invalid')
            record={'article_index':row['article_index'],'article':article,'graph':graph,'row':sft,
                'total_tokens':full,'prompt_tokens':prompt,'target_tokens':target,'original_graph_sha256':row['original_graph_sha256']}
            candidates.append(record);labels.update(e['label'] for e in graph['entities']);relations.update(e['relation'] for e in graph['relations'])
            if row['article_index'] in {159,212,367,399,1253,1980,6616}:
                sample_changes.append({'article_index':row['article_index'],'title':article['title'],'source_abstract':article['abstract'],
                    'before_semantic_review':unpacked(row['base_graph']),'after':graph,'edits':local,'semantic_review':semantic,'training_sample':sft})
            if len(candidates)%500==0:print(json.dumps({'stage':'token_audit','eligible_records':len(candidates)}),flush=True)
    if not candidates:raise ValueError('no reviewed, valid, length-safe samples available')
    assignments,groups=split_groups(candidates,args.dev_fraction,args.seed)
    train=[r for r in candidates if assignments[r['article_index']]=='train'];dev=[r for r in candidates if assignments[r['article_index']]=='dev']
    write_rows(out/'train.json',train);write_rows(out/'dev.json',dev);write_rows(out/'full.json',candidates)
    registry={}
    for split in ['train','dev','full']:
        registry['medicalner_articles_schema1026_'+split]={'file_name':split+'.json','formatting':'sharegpt',
            'columns':{'messages':'messages'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}}
    write_json(out/'dataset_info.json',registry)
    sidecar=[]
    for record in candidates:
        index=record['article_index'];sidecar.append({'article_index':index,'split':assignments[index],
            'group_id':groups['group_ids'][index],'source':record['article'].get('source'),'doi':record['article'].get('doi'),
            'title':record['article']['title'],'abstract_sha256':hashlib.sha256(record['article']['abstract'].encode()).hexdigest(),
            'total_tokens':record['total_tokens'],'target_tokens':record['target_tokens'],'sample_sha256':fingerprint(record['row'])})
    write_json(out/'sample_manifest.json',sidecar)
    write_json(out/'preview.json',[r['row'] for r in candidates[:3]])
    write_json(args.run_dir/'before_after_examples.json',sample_changes)
    lengths=sorted(r['total_tokens'] for r in candidates)
    manifest={'created_at':now(),'schema_version':EXTRACTION_SCHEMA_VERSION,'schema_sha256':SCHEMA_SOURCE_SHA256,
        'source_extraction_run':cleaning_contract['source_run'],
        'cleaning_run':str(args.run_dir),'reference_training_file':str(REFERENCE_TRAIN),'reference_dev_file':str(REFERENCE_DEV),
        'format':'ShareGPT messages, output-only <output> compact JSON </output>',
        'assistant_reasoning_blocks':0,'merge_with_existing_training_data':False,'relation_oversampling':False,
        'review_status_counts':status_counts,'cleaned_graph_records':status_counts.get('reviewed',0),
        'eligible_samples':len(candidates),'train_samples':len(train),'dev_samples':len(dev),
        'excluded_samples':len(excluded),'excluded_reason_counts':dict(Counter(e['status'] for e in excluded)),
        'total_entities':sum(labels.values()),'total_relations':sum(relations.values()),'entity_label_counts':dict(labels),
        'relation_type_counts':dict(relations),'edit_counts':dict(operations),
        'split_audit':{k:v for k,v in groups.items() if k!='group_ids'},
        'length_audit':{'tokenizer':str(args.tokenizer),'local_files_only':True,'chat_template_thinking':False,'cutoff_len':args.cutoff_len,
            'included_min_tokens':min(lengths),'included_median_tokens':lengths[len(lengths)//2],
            'included_p95_tokens':lengths[round((len(lengths)-1)*.95)],'included_max_tokens':max(lengths),
            'included_over_cutoff':0,'excluded_over_cutoff':sum(e['status']=='excluded_cutoff' for e in excluded)},
        'quality_gate':{'schema_validation_errors':0,'source_span_errors':0,'self_relations':0,'identical_duplicate_entities':0,
            'identical_duplicate_relations':0,'train_dev_shared_paper_or_trial_keys':0,'semantic_model_review_required':True},
        'medical_gold_status':'automatically cleaned and model-reviewed; not an independently annotated clinical gold set'}
    for split,records in [('train',train),('dev',dev),('full',candidates)]:
        manifest[split+'_file_sha256']=hashlib.sha256((out/(split+'.json')).read_bytes()).hexdigest()
    write_json(out/'training_manifest.json',manifest);write_json(args.run_dir/'training_exclusions.json',excluded)
    print(json.dumps({k:v for k,v in manifest.items() if k in {'eligible_samples','train_samples','dev_samples','excluded_samples','excluded_reason_counts','total_entities','total_relations','length_audit','quality_gate'}},ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=CLEAN_RUN)
    parser.add_argument('--output-dir',type=Path,default=TRAIN_DIR)
    parser.add_argument('--tokenizer',type=Path,default=ROOT/'models/adapters/qwen3-8b-cot-pro858')
    parser.add_argument('--cutoff-len',type=int,default=16384)
    parser.add_argument('--dev-fraction',type=float,default=.1)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if not 0<args.dev_fraction<.5:parser.error('dev fraction must be between 0 and 0.5')
    build(args)


if __name__=='__main__':main()
