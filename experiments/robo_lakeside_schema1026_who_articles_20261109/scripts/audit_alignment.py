import collections,copy,json,re,sys
from pathlib import Path
RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parents[1]
sys.path.insert(0,str(RUN/'code/src'))
from kg_lora.extraction_schema import NODE_TYPES,RELATION_TYPES,validate_generated_graph,realign_typographic_source_spans
raw=json.loads((ROOT/'data/raw/mental_disorders_20251125_165535.json').read_text())['entities']
by_id={r['id']:r for r in raw}
chunks=json.loads((ROOT/'data/snapshots/deepseek_watermark_20260804_182312/chunks.json').read_text())
by_input=collections.defaultdict(list)
for chunk in chunks:by_input[chunk.get('input_used') or chunk['input']].append(chunk)
renames={'is_core_symptom_of':'is_symptom_of','is_associated_symptom_of':'is_symptom_of','required_for_diagnosis_of':'required_for','supports_diagnostic_criterion':'supports_Diagnostic Criterion_of'}
summary={};examples=[]
for split in ['train','dev']:
    f=ROOT/f'data/llamafactory/relations_v2_output_only/deepseek_watermark_20260804_182312_output_only_full_groupdisjoint_{split}_relations_v2.json'
    rows=json.loads(f.read_text());seen=set();errors=collections.Counter();unmapped=collections.Counter();valid=0;groups=set();failure_indices=[]
    for i,row in enumerate(rows):
        key=json.dumps(row,sort_keys=True,ensure_ascii=False)
        if key in seen:continue
        seen.add(key)
        text=row['messages'][1]['content'].split('\nMedical text:\n',1)[1]
        graph=json.loads(row['messages'][-1]['content'].split('<output>',1)[1].split('</output>',1)[0])
        candidates=by_input[text]
        assert candidates,(split,i,'missing provenance')
        codes={e['properties'].get('ICD-11 Code') for e in graph['entities'] if e['label']=='Disease'}
        selected=[x for x in candidates if x['snapshot_provenance']['source_code'] in codes]
        if not selected:selected=candidates
        assert len({x['snapshot_provenance']['source_id'] for x in selected})==1,(split,i,'ambiguous provenance')
        record=by_id[selected[0]['snapshot_provenance']['source_id']]
        groups.add(record['id'])
        graph=json.loads(row['messages'][-1]['content'].split('<output>',1)[1].split('</output>',1)[0])
        blocked=[]
        for e in graph['entities']:
            for prop in list(e['properties']):
                if prop not in NODE_TYPES[e['label']]['properties']:
                    if prop!='Category':blocked.append('property:'+e['label']+':'+prop)
                    del e['properties'][prop]
        entities={e['id']:e for e in graph['entities']}
        for r in graph['relations']:
            if r['relation']=='has_diagnostic_criterion':r['source'],r['target']=r['target'],r['source'];r['relation']='required_for'
            elif r['relation']=='rules_out' and entities[r['source']]['label']=='Disease':r['relation']='differentiates_from'
            elif r['relation']=='supports_diagnosis_of' and entities[r['source']]['label']=='Symptom':r['relation']='suggests'
            elif r['relation']=='causes' and entities[r['source']]['label']=='Etiology':r['relation']='contributes_to'
            else:r['relation']=renames.get(r['relation'],r['relation'])
            pair=(entities[r['source']]['label'],entities[r['target']]['label'])
            if r['relation'] not in RELATION_TYPES or pair not in RELATION_TYPES[r['relation']].allowed_pairs:blocked.append('relation:'+str(pair)+':'+r['relation'])
        realign_typographic_source_spans(graph,source_context=text,source_title=record['title'],source_code=record['code'])
        problem=validate_generated_graph(graph,source_context=text,source_title=record['title'],source_code=record['code'])
        if problem or blocked:
            failure_indices.append(i)
            for error in problem:errors[re.sub(r'\[\d+\]','[*]',error).split(':',1)[0]]+=1
            unmapped.update(blocked)
            if len(examples)<15:examples.append({'split':split,'index':i,'code':record['code'],'blocked':blocked,'errors':problem[:10]})
        else:valid+=1
    summary[split]={'original_rows':len(rows),'unique_rows':len(seen),'source_groups':len(groups),'valid_after_migration':valid,'needs_review':len(failure_indices),'error_counts':dict(errors),'unmapped':dict(unmapped),'failure_indices':failure_indices}
report={'summary':summary,'examples':examples}
(RUN/'reports/legacy_alignment_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2)[:15000])
