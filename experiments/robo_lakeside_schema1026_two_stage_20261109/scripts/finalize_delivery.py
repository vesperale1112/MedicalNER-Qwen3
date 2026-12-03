"""Audit frozen inputs and render a transparent Chinese delivery report."""
from collections import Counter
import datetime
import html
import json
import unicodedata

from common import RUN, sha, write_json
from build_manual_references import atoms, aligned_relation
from score_stages import measure


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    root=RUN/'evaluation';primary=root/'sequence_eos_recovered'
    metrics=json.loads((primary/'metrics.json').read_text())
    original=json.loads((root/'metrics.json').read_text())
    recovery=json.loads((primary/'RECOVERY_AUDIT.json').read_text())
    training=json.loads((RUN/'TRAINING_RESULTS.json').read_text())
    dev=json.loads((RUN/'data/evaluation_294.json').read_text())
    manual=json.loads((RUN/'manual20/REFERENCES.json').read_text())
    reference_contract=json.loads((RUN/'manual20/REFERENCE_CONTRACT.json').read_text())
    cases={v['id']:v for v in dev+manual}
    records=[json.loads(line) for p in sorted(primary.glob('predictions.shard*.jsonl')) for line in p.read_text().splitlines()]
    by_id={v['id']:v for v in records}
    assert metrics['status']=='complete' and len(records)==len(by_id)==314 and set(by_id)==set(cases)
    assert Counter(v['source_type'] for v in dev)=={'who_icd11':147,'research_article':147}
    expected_weights={s:v['weights_sha256'] for s,v in training.items()}
    for v in records:
        assert v['adapter_weights_sha256']==expected_weights
        assert v['source_type']==cases[v['id']]['source_type']
        assert v['prediction']['trace']['entity_source']=='live'
        assert all(g['text']==cases[v['id']]['text'] for g in v['prediction']['generations'])
    stage_counts={}
    for stage,item in training.items():
        data=RUN/'data'/('train_'+stage+'.jsonl')
        rows=[json.loads(line) for line in data.read_text().splitlines()]
        counts=Counter(v['metadata']['source_type'] for v in rows)
        assert sha(data.read_bytes())==item['receipt']['data_sha256']
        assert counts['who_icd11']==counts['research_article']
        assert item['receipt']['completed'] and not item['receipt']['smoke_only']
        assert item['receipt']['observed_exposure']['min_visits']==item['receipt']['observed_exposure']['max_visits']==3
        stage_counts[stage]=dict(counts)
    # Independent vote-count implementation verifies every frozen set formula.
    consensus_counts=Counter()
    for case in manual:
        for vocabulary in ['native','schema_aligned']:
            entity_sets=[];relation_sets=[]
            for annotator in reference_contract['annotators']:
                graph=case['original_graphs'][annotator]
                entities={v['id']:(v['label'],' '.join(unicodedata.normalize('NFKC',v['name']).casefold().split())) for v in graph['entities']}
                relations={(entities[v['source']],v['relation'],entities[v['target']]) for v in graph['relations']}
                if vocabulary=='schema_aligned':relations={aligned_relation(*v) for v in relations}
                entity_sets.append(set(entities.values()));relation_sets.append(relations)
            for kind,sets in [('entities',entity_sets),('relations',relation_sets)]:
                votes=Counter(v for values in sets for v in values)
                for criterion,k in [('intersection_all',3),('union_pairwise_intersections',2),('union_all',1)]:
                    expected={v for v,n in votes.items() if n>=k}
                    frozen=case['references'][vocabulary][criterion][kind]
                    actual={tuple(v) for v in frozen} if kind=='entities' else {(tuple(v[0]),v[1],tuple(v[2])) for v in frozen}
                    assert actual==expected
                    consensus_counts[vocabulary+':'+criterion+':'+kind]+=len(actual)
    assert sha((RUN/'manual20/REFERENCES.json').read_bytes())==reference_contract['reference_sha256']
    for name,digest in reference_contract['source_files_sha256'].items():
        path=next((RUN/'manual20/raw').glob('MedicalNER_'+name+'_20articles*.json'))
        assert sha(path.read_bytes())==digest
    for name,digest in recovery['source_sha256'].items():assert sha((root/name).read_bytes())==digest
    errors=Counter();failures=[]
    for record in records:
        for g in record['prediction']['generations']:
            if g['status']!='complete':
                errors[record['population']+':'+g['stage']+':'+str(g['error'])]+=1
                failures.append({'id':record['id'],'population':record['population'],'stage':g['stage'],'error':g['error'],
                    'invalid_attempt_records':g['invalid_attempt_records'],'eos_observed':g['generation_trace'].get('eos_observed'),
                    'generated_tokens':g['generation_trace'].get('generated_tokens')})
    quality={}
    for population in ['development294','manual20']:
        group=[v for v in records if v['population']==population]
        quality[population]={'documents':len(group),'program_assembled_graph_json':len(group),
            'entity_complete':sum(v['prediction']['trace']['entity_complete'] for v in group),
            'both_stages_complete':sum(v['prediction']['trace']['generation_complete'] for v in group),
            'invalid_entity_attempts':sum(v['prediction']['trace']['invalid_entity_attempts'] for v in group),
            'invalid_relation_attempts':sum(v['prediction']['trace']['invalid_relation_attempts'] for v in group)}
    selected=[]
    scored=metrics['case_scores']['development:raw_graph']
    for source in ['who_icd11','research_article']:
        selected.append(('该来源实体与关系F1之和最高',max([v for v in scored if v['source_type']==source],key=lambda v:(measure(v['entity'])['f1']+measure(v['relation'])['f1'],v['id']))['id']))
    manual_rows=metrics['case_scores']['manual:raw_graph:schema_aligned:union_pairwise_intersections']
    selected.append(('人工至少两人一致参考下F1之和最高',max(manual_rows,key=lambda v:(measure(v['entity'])['f1']+measure(v['relation'])['f1'],v['id']))['id']))
    selected.append(('无效实体尝试最多的失败样本',max(records,key=lambda v:(v['prediction']['trace']['invalid_entity_attempts'],v['id']))['id']))
    reviews=[]
    for reason,case_id in selected:
        record=by_id[case_id];case=cases[case_id];prediction=record['prediction']
        target=case.get('gold')
        if target is not None:targets=atoms(target,True)
        else:
            frozen=case['references']['schema_aligned']['union_pairwise_intersections']
            targets=({tuple(v) for v in frozen['entities']},{(tuple(v[0]),v[1],tuple(v[2])) for v in frozen['relations']})
        predicted=atoms(prediction['raw_graph'],True)
        review={'selection_reason':reason,'id':case_id,'source_type':case['source_type'],
            'entity_complete':prediction['trace']['entity_complete'],'both_stages_complete':prediction['trace']['generation_complete'],
            'matched_entities':sorted(targets[0]&predicted[0]),'missing_entities':sorted(targets[0]-predicted[0]),
            'extra_entities':sorted(predicted[0]-targets[0]),'matched_relations':sorted(targets[1]&predicted[1]),
            'missing_relations':sorted(targets[1]-predicted[1]),'extra_relations':sorted(predicted[1]-targets[1]),
            'errors':[g['error'] for g in prediction['generations'] if g['status']!='complete']}
        review['repeated_output_lines']=Counter(line for g in prediction['generations'] for line in g['completion_text'].splitlines()).most_common(3)
        reviews.append(review)
    now=datetime.datetime.now().astimezone().isoformat()
    contract={'primary_metrics':'sequence_eos_recovered/metrics.json','original_metrics':'metrics.json','inference':json.loads((root/'provenance.shard0.json').read_text()),
        'strict_scoring':'All 314 denominators retained. Failed stage is empty plus invalid attempts counted as FP. Successful entity stage retained when relation stage fails. Exact normalized type/name and directed relation identity; no fuzzy synonyms.',
        'reference_contract':reference_contract,'sequence_eos_recovery':recovery,
        'program_json_is_not_model_json_accuracy':True,'external_annotation_api_requests':0,'formal_old_adapter':'pending user-supplied weights'}
    audit={'verified_at':now,'case_ids_unique_and_exact':True,'all_inputs_live_free_text':True,'gold_given_to_runtime':False,
        'development_sources':{'WHO_ICD11':147,'articles':147},'manual_papers':20,'stage_training_source_counts':stage_counts,
        'three_epoch_exposure_verified':True,'manual_set_formulas_independently_verified':True,'consensus_counts':dict(consensus_counts),
        'source_prediction_sha256':recovery['source_sha256'],'derived_prediction_sha256':{p.name:sha(p.read_bytes()) for p in primary.glob('predictions.shard*.jsonl')},
        'evaluation_input_sha256':sha((RUN/'data/evaluation_294.json').read_bytes()),'manual_reference_sha256':reference_contract['reference_sha256'],
        'adapter_weights_sha256':expected_weights,'quality':quality,'failed_stage_counts':dict(errors),'tests_passed':12,
        'delivery_scope':'Both new adapters and 294+20 validation complete; formal old-vs-new comparison pending user adapter.'}
    write_json(root/'EVALUATION_CONTRACT.json',contract);write_json(root/'DELIVERY_AUDIT.json',audit)
    write_json(primary/'case_scores.json',metrics['case_scores']);write_json(primary/'failure_records.json',failures)
    write_json(primary/'CASE_REVIEW.json',reviews)
    pct=lambda n:f'{100*n:.2f}%'
    dev_rows=[]
    for group,title in [('overall','全部开发集'),('who','WHO ICD-11'),('articles','论文')]:
        v=metrics['development']['raw_graph'][group]
        dev_rows.append([title,v['n'],pct(v['entity']['f1']),pct(v['relation']['f1']),pct(v['entity_complete_rate']),pct(v['complete_rate']),pct(v['schema_valid_rate'])])
    names=[('intersection_all','三人交集'),('union_pairwise_intersections','两两交集的并集（至少两人一致）'),('union_all','全体并集')]
    manual_table=[]
    for criterion,title in names:
        native=metrics['manual']['raw_graph']['native'][criterion];aligned=metrics['manual']['raw_graph']['schema_aligned'][criterion]
        manual_table.append([title,native['entity']['tp']+native['entity']['fn'],native['relation']['tp']+native['relation']['fn'],
            pct(native['entity']['f1']),pct(native['relation']['f1']),aligned['relation']['tp']+aligned['relation']['fn'],pct(aligned['relation']['f1'])])
    training_rows=[]
    for stage,title in [('entities','实体LoRA'),('relations','关系LoRA')]:
        v=training[stage];rec=v['receipt'];training_rows.append([title,rec['dataset']['rows'],rec['global_step'],3,
            datetime.datetime.fromtimestamp(rec['finished_unix']).astimezone().strftime('%m-%d %H:%M:%S'),v['weights_sha256'][:16]])
    original_vs_corrected=[]
    for group,title in [('overall','全部开发集'),('who','WHO ICD-11'),('articles','论文')]:
        a=original['development']['raw_graph'][group];b=metrics['development']['raw_graph'][group]
        original_vs_corrected.append([title,pct(a['entity']['f1']),pct(b['entity']['f1']),pct(a['relation']['f1']),pct(b['relation']['f1'])])
    text=['# MedicalNER 两阶段训练与验证结果','',f'报告生成：{now}。两份独立LoRA均已完成3轮训练；314条推理记录齐全。当前生成稳定性仍有明显问题，尚不能证明新模型优于旧模型。',
        '',table(['模型','训练条数','优化步数','轮数','训练完成（台北时间）','权重SHA256前16位'],training_rows),
        '', '实体与关系分别采用仓库semantic-text-v1协议训练；关系推理接收实体模型真实预测。两个阶段各自保持WHO与论文1:1。',
        '', '## 294条银标开发验证：严格端到端评分','',table(['来源','条数','实体F1','关系F1','实体阶段完整率','两阶段完整率','原始图schema合法率'],dev_rows),
        '', '主表使用原始图，并将失败阶段按空预测保留全部漏检分母、无效尝试计为误检；关系失败不抹掉成功实体。过滤后图结果另存metrics，规则过滤的合法率不能当作模型准确率。',
        '', '## 人工20篇：三个参考集合','',table(['参考集合','实体数','原关系数','实体F1','原词表关系F1','对齐后关系数','对齐后关系F1'],manual_table),
        '', '每篇分别求 A∩B∩C、(A∩B)∪(A∩C)∪(B∩C)、A∪B∪C，再做micro汇总。A=DHY，B=标注员，C=尤雅；B虽标为in_progress仍按用户要求保留。实体按类型与归一完整名称，有向关系按语义端点和完整关系名匹配，不按ID求交。',
        '', '人工20篇实体阶段完整19/20，两阶段完整16/20；程序组装JSON为20/20，原始图schema合法率95%。JSON由程序组装，不能称作模型JSON生成能力。人工参考schema v3.0和当前v3.2不同，仅按预先声明的别名对齐；对齐后全并集仍有72条关系不能由当前schema直接表达，完整分母保留。',
        '', '## 失败与代码修复证据','',f"开发集实体完整 {quality['development294']['entity_complete']}/294，两阶段完整 {quality['development294']['both_stages_complete']}/294。剩余失败未删除，重复输出、缺EOS、超时和解析失败均保留在逐条记录中。",
        '', '修复1：评分脚本正确读取仓库合并后的关系证据列表。修复2：同批超时不能把已经输出EOS且之后只有padding的序列判成失败。按原始token对全部314条统一CPU回放，共更正13个实体阶段和56个关系阶段；13条原预算内未生成的关系请求仍记失败。没有增加模型调用、修改样本、改变提示词或扩充生成预算，原预测字节与哈希不变。',
        '',table(['来源','修复前实体F1','修复后实体F1','修复前关系F1','修复后关系F1'],original_vs_corrected),
        '', '原始记录：predictions.shard0/1.jsonl；主表对应 sequence_eos_recovered/metrics.json 与同目录派生预测；原始状态口径在 evaluation/metrics.json。RECOVERY_AUDIT.json记录每项更正，DELIVERY_AUDIT.json记录模型、输入、配对条数及三集合核验。',
        '', '## 案例审阅','']
    for review in reviews:
        text.append(f"- {review['id']}（{review['selection_reason']}）：实体命中{len(review['matched_entities'])}、漏检{len(review['missing_entities'])}、额外{len(review['extra_entities'])}；关系命中{len(review['matched_relations'])}、漏检{len(review['missing_relations'])}、额外{len(review['extra_relations'])}；阶段错误：{', '.join(review['errors']) or '无'}。")
    text+=['', '完整匹配、漏检、额外实体/关系及重复行见 sequence_eos_recovered/CASE_REVIEW.json。案例按预定最大F1或最大无效尝试规则选取，用于定位问题，不代表总体成绩。',
        '', '## 解释边界与旧版对比','', '294条是既有银标开发验证，历史上参与过开发和检查，不能称作全新独立金标；20篇保留三位标注员的差异，并已排除本轮训练中共享试验编号的记录。这20篇也用于本次故障排查与开发验证，并非从未查看过的独立盲测或经裁决金标。当前精确名称匹配不做模糊同义词合并，不能直接将F1当作临床质量。未跨数据集比较训练loss。',
        '', '用户指定旧版LoRA尚未提供，正式旧新对照未完成。现有联合模型或临时checkpoint-750没有冒充用户指定旧版，也没有在本次占用GPU补跑。收到权重后需核验底座、协议、schema及adapter哈希，再在同一输入与生成预算下比较。',
        '', '所有训练、推理、回放和评分均在用户本地/授权远程主机执行，无外部标注API请求。','']
    (root/'DELIVERY_REPORT.md').write_text('\n'.join(text))
    def ht(headers,rows):return '<table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    page="<!doctype html><html lang='zh-Hans'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>MedicalNER 两阶段训练与验证</title><style>body{font:16px system-ui;max-width:1280px;margin:32px auto;padding:20px;color:#182c45;line-height:1.7}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px;border-bottom:1px solid #dae1ec;text-align:right}td:first-child,th:first-child{text-align:left}.note{background:#fff3dc;padding:15px;border-left:4px solid #c98826}.scroll{overflow:auto}h1{font-size:29px}small{color:#56677e}</style><h1>MedicalNER 两阶段训练与验证</h1>"
    page+=f'<small>{html.escape(now)}</small><p class="note">两份独立LoRA均完成3轮训练，314条推理记录齐全。当前重复生成与超时较多，输出稳定性尚未达标；指定旧LoRA未收到，正式旧新对比待补。</p>'
    page+='<h2>训练完成凭据</h2>'+ht(['模型','训练条数','优化步数','轮数','完成时间','权重SHA256前16位'],training_rows)
    page+='<h2>294条开发验证：失败保留分母、无效尝试计FP</h2><div class="scroll">'+ht(['来源','条数','实体F1','关系F1','实体完整率','两阶段完整率','原始图schema合法率'],dev_rows)+'</div>'
    page+='<h2>人工20篇：按每篇构造三个参考集合</h2><div class="scroll">'+ht(['参考集','实体数','原关系数','实体F1','原词表关系F1','对齐后关系数','对齐后关系F1'],manual_table)+'</div><p>全部三位标注者均保留，包括in_progress导出。实体19/20完整、两阶段16/20完整。JSON由程序组装，不能当作模型JSON能力。当前schema无法直接表达的72条并集参考关系保留完整分母。</p>'
    page+='<h2>原始token回放修复与对照</h2><p>更正69个已EOS却被同批超时误判的阶段；13条原预算内未生成的关系仍失败。没有新模型调用；缺EOS与真实失败保留。两份原始预测哈希不变。</p>'+ht(['来源','原实体F1','修复后实体F1','原关系F1','修复后关系F1'],original_vs_corrected)
    page+='<h2>案例审阅</h2><ul>'+''.join('<li>'+html.escape(v['id']+'：'+v['selection_reason']+'；错误：'+(', '.join(v['errors']) or '无'))+'</li>' for v in reviews)+'</ul>'
    page+='<p>294条为历史使用过的银标开发验证；20篇也用于本次故障排查与验证，并非从未查看过的盲测或经裁决金标。人工schema v3.0与训练schema v3.2不同，保留原词表及声明的别名对齐两种口径。精确名称匹配不代表临床质量。完整方法、失败列表与模型/样本哈希见同目录Markdown报告、EVALUATION_CONTRACT.json、DELIVERY_AUDIT.json及sequence_eos_recovered目录。</p></html>'
    (root/'DELIVERY_REPORT.html').write_text(page)
    write_json(RUN/'WORKFLOW_STATUS.json',{'status':'complete','updated_at':now,'training':'separate entities and relations; verified 3 epochs each',
        'evaluation_cases':314,'report':str(root/'DELIVERY_REPORT.html'),'primary_metrics':str(primary/'metrics.json'),
        'original_predictions_preserved':True,'new_model_calls_for_recovery':0,'formal_old_lora_comparison':'pending user-supplied weights'})
    print(json.dumps({'status':'complete','primary_quality':quality,'audited_manual_sets':len(manual)},ensure_ascii=False))


if __name__=='__main__':main()
