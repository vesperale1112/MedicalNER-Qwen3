"""Full denominators for 294 dev rows and the three requested 20-paper pools."""
from collections import Counter
import argparse
import csv
import html
import json

from common import RUN, sha, write_json
from build_manual_references import atoms, aligned_relation
from infer_stages import read_complete
from kg_agent.contracts import ONTOLOGY
from data_repair.text_normalization import find_mentions


def counters(reference,prediction):
    target,pred=set(reference),set(prediction)
    return {'tp':len(target&pred),'fp':len(pred-target),'fn':len(target-pred)}


def measure(value):
    tp,fp,fn=(value[key] for key in ['tp','fp','fn'])
    return {**value,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def thaw_entities(rows):return {tuple(row) for row in rows}
def thaw_relations(rows):return {(tuple(row[0]),row[1],tuple(row[2])) for row in rows}


def aggregate(rows):
    value={'n':len(rows)}
    for key in ['entity','relation']:
        value[key]=measure({field:sum(row[key][field] for row in rows) for field in ['tp','fp','fn']})
    value['complete_rate']=sum(row['complete'] for row in rows)/len(rows) if rows else 0.
    value['entity_complete_rate']=sum(row.get('entity_complete',row['complete']) for row in rows)/len(rows) if rows else 0.
    for key in ['schema_valid','grounding_valid']:
        available=[row[key] for row in rows if key in row]
        value[key+'_rate']=sum(available)/len(available) if available else None
    return value


def evidence_grounded(evidence,text):
    """Check string quotes and the lists emitted by the repository merger."""
    if isinstance(evidence,str):
        return bool(evidence.strip()) and bool(find_mentions(evidence,text))
    if isinstance(evidence,(list,tuple)):
        return bool(evidence) and all(evidence_grounded(quote,text) for quote in evidence)
    return False


def graph_quality(graph,text):
    labels=set(ONTOLOGY['node_labels'])
    pairs={(row['source_label'],row['relation'],target) for row in ONTOLOGY['source_relations'] for target in row['target_labels']}
    by_id={entity['id']:entity for entity in graph['entities']}
    schema_valid=len(by_id)==len(graph['entities']) and all(entity['label'] in labels for entity in graph['entities'])
    grounding_valid=all(bool(find_mentions(entity['name'],text)) for entity in graph['entities'])
    for edge in graph['relations']:
        source,target=by_id.get(edge['source']),by_id.get(edge['target'])
        schema_valid=schema_valid and source is not None and target is not None and edge['source']!=edge['target']
        if source is not None and target is not None:schema_valid=schema_valid and (source['label'],edge['relation'],target['label']) in pairs
        grounding_valid=grounding_valid and evidence_grounded(edge.get('evidence_texts',edge.get('evidence','')),text)
    return {'schema_valid':bool(schema_valid),'grounding_valid':bool(grounding_valid)}


def evaluate(reference_graph,predicted_graph,complete,aligned=False,entity_complete=None,invalid_entities=0,invalid_relations=0):
    target_entities,target_relations=atoms(reference_graph,aligned)
    entities,relations=atoms(predicted_graph,aligned)
    # Strict complete-generation score: failures keep every gold denominator.
    if entity_complete is None:entity_complete=complete
    if not entity_complete:entities=set()
    if not complete:relations=set()
    result={'entity':counters(target_entities,entities),'relation':counters(target_relations,relations),'complete':complete,'entity_complete':entity_complete}
    result['entity']['fp']+=invalid_entities
    result['relation']['fp']+=invalid_relations
    return result


def main(directory=None):
    directory=directory or RUN/'evaluation';directory.mkdir(parents=True,exist_ok=True)
    dev={case['id']:case for case in json.loads((RUN/'data/evaluation_294.json').read_text())}
    manual={case['id']:case for case in json.loads((RUN/'manual20/REFERENCES.json').read_text())}
    results=json.loads((RUN/'TRAINING_RESULTS.json').read_text())
    records=read_complete(directory/'predictions.shard0.jsonl')+read_complete(directory/'predictions.shard1.jsonl')
    by_id={record['id']:record for record in records};assert len(by_id)==len(records)
    expected_hashes={stage:item['weights_sha256'] for stage,item in results.items()}
    for record in records:assert record['adapter_weights_sha256']==expected_hashes
    evaluated_dev=[case_id for case_id in dev if case_id in by_id]
    evaluated_manual=[case_id for case_id in manual if case_id in by_id]
    report={'status':'complete' if len(evaluated_dev)==294 and len(evaluated_manual)==20 else 'partial',
            'development_evaluated':len(evaluated_dev),'manual_evaluated':len(evaluated_manual),'expected_development':294,'expected_manual':20,
            'training':{stage:{'adapter':item['adapter'],'weights_sha256':item['weights_sha256'],'rows':item['receipt']['dataset']['rows'],
                               'global_step':item['receipt']['global_step'],'epochs':item['receipt']['parameters']['epochs'],
                               'completed':item['receipt']['completed'],'min_row_visits':item['receipt']['observed_exposure']['min_visits']} for stage,item in results.items()},
            'development':{},'manual':{},'case_scores':{},'formal_old_lora_comparison':'pending user-supplied previous weights','external_api_requests':0}
    for view in ['raw_graph','filtered_graph']:
        report['development'][view]={}
        case_rows=[]
        for case_id in evaluated_dev:
            record=by_id[case_id];prediction=record['prediction'];complete=bool(prediction['trace']['generation_complete'])
            trace=prediction['trace']
            score=evaluate(dev[case_id]['gold'],prediction[view],complete,aligned=True,entity_complete=trace.get('entity_complete',complete),
                           invalid_entities=int(trace.get('invalid_entity_attempts',0)),invalid_relations=int(trace.get('invalid_relation_attempts',0)))
            score.update(id=case_id,source_type=dev[case_id]['source_type'])
            score.update(graph_quality(prediction[view],dev[case_id]['text']))
            case_rows.append(score)
        for label,origin in [('overall',None),('who','who_icd11'),('articles','research_article')]:
            report['development'][view][label]=aggregate([row for row in case_rows if origin is None or row['source_type']==origin])
        report['case_scores']['development:'+view]=case_rows
        report['manual'][view]={}
        for vocabulary in ['native','schema_aligned']:
            report['manual'][view][vocabulary]={}
            for criterion in ['intersection_all','union_pairwise_intersections','union_all']:
                rows=[]
                for case_id in evaluated_manual:
                    prediction=by_id[case_id]['prediction'];complete=bool(prediction['trace']['generation_complete'])
                    entities,relations=atoms(prediction[view],aligned=vocabulary=='schema_aligned')
                    trace=prediction['trace']
                    if not trace.get('entity_complete',complete):entities=set()
                    if not complete:relations=set()
                    reference=manual[case_id]['references'][vocabulary][criterion]
                    score={'id':case_id,'entity':counters(thaw_entities(reference['entities']),entities),
                           'relation':counters(thaw_relations(reference['relations']),relations),'complete':complete,'entity_complete':bool(trace.get('entity_complete',complete)),
                           'reference_edges_outside_current_schema':len(reference['reference_edges_outside_current_schema'])}
                    score['entity']['fp']+=int(trace.get('invalid_entity_attempts',0))
                    score['relation']['fp']+=int(trace.get('invalid_relation_attempts',0))
                    score.update(graph_quality(prediction[view],manual[case_id]['text']))
                    rows.append(score)
                value=aggregate(rows)
                value['reference_edges_outside_current_schema']=sum(row['reference_edges_outside_current_schema'] for row in rows)
                report['manual'][view][vocabulary][criterion]=value
                report['case_scores']['manual:'+view+':'+vocabulary+':'+criterion]=rows
    report['failures']=[{'id':record['id'],'population':record['population'],'trace':{key:record['prediction']['trace'].get(key) for key in ['generation_complete','failed_calls','budget_exhaustions','deadline_exhausted','invalid_entity_attempts','invalid_relation_attempts']}} for record in records if not record['prediction']['trace']['generation_complete']]
    write_json(directory/'metrics.json',report)
    pct=lambda value:f'{value*100:.1f}%'
    lines=['# MedicalNER 实体与关系独立训练评估','',f"实体与关系分别训练并保存独立 adapter；开发验证完成 {len(evaluated_dev)}/294，人工论文测试完成 {len(evaluated_manual)}/20。",'',
           '原始实体/关系语义输出、程序过滤后的图分别记录；主表使用端到端原始图，关系输入为实体模型真实预测，不使用 oracle 实体。', '',
           '| 开发验证 | 条数 | 实体 P | 实体 R | 实体 F1 | 关系 P | 关系 R | 关系 F1 | 实体完整率 | 两阶段完整率 | schema合法率 | 原文依据合规率 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    table=[]
    for group,title in [('overall','总体'),('who','WHO ICD-11'),('articles','论文')]:
        value=report['development']['raw_graph'][group]
        values=[title,str(value['n']),*(pct(value[metric][field]) for metric in ['entity','relation'] for field in ['precision','recall','f1']),pct(value['entity_complete_rate']),pct(value['complete_rate']),pct(value['schema_valid_rate']),pct(value['grounding_valid_rate'])]
        lines.append('| '+' | '.join(values)+' |');table.append(values)
    lines+=['','| 人工20篇参考集 | 实体数 | 关系数 | 实体 F1 | 关系 F1 | 新schema不能直接表达的参考关系 |','|---|---:|---:|---:|---:|---:|']
    names={'intersection_all':'三人交集 A∩B∩C','union_pairwise_intersections':'两两交集的并集（至少两人一致）','union_all':'全体并集 A∪B∪C'}
    manual_table=[]
    for criterion,title in names.items():
        value=report['manual']['raw_graph']['schema_aligned'][criterion]
        values=[title,str(value['entity']['tp']+value['entity']['fn']),str(value['relation']['tp']+value['relation']['fn']),pct(value['entity']['f1']),pct(value['relation']['f1']),str(value['reference_edges_outside_current_schema'])]
        lines.append('| '+' | '.join(values)+' |');manual_table.append(values)
    lines+=['','人工集合按每篇论文分别计算，实体使用（类型、规范化完整名称），关系使用（有向语义端点、完整关系名）。不按标注员ID求交，不要求不同标注者使用完全相同证据引文。全部三名标注者均保留，包括状态in_progress的导出。',
            '', '人工标注原schema和当前schema不同；同时输出原词表与保守别名对齐结果。不能安全映射的关系保留在完整分母中，不猜测临床用药指征或关系方向，也不通过删除这些参考边抬高分数。',
            '', '模型输出是仓库semantic-text-v1三列实体、六列关系协议，JSON由程序组装，因此JSON可解析本身不是模型准确率指标。失败阶段按空预测保留全部漏检分母及非法尝试的误检；关系失败时，已成功完成的实体阶段仍正常计分。超时、缺EOS、解析失败及部分输出完整保留。schema合法率和原文依据合规率针对组装后的图，空图可能合法，必须结合完整率与F1阅读。',
            '', '294条是既有银标开发验证，不能称作全新独立临床金标测试。20篇原始标注未参加本轮训练；已排除训练中匹配其试验编号的论文，原始标注、集合构造与schema差异均有审计。',
            '', '用户指定旧LoRA尚待提供，正式旧新对比未完成。', '']
    (directory/'REPORT.md').write_text('\n'.join(lines))
    def html_table(rows,headers):return '<table><tr>'+''.join('<th>'+html.escape(value)+'</th>' for value in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(value)+'</td>' for value in row)+'</tr>' for row in rows)+'</table>'
    page="<!doctype html><html lang='zh'><meta charset='utf-8'><title>MedicalNER 两阶段评估</title><style>body{font:17px system-ui;max-width:1200px;margin:40px auto;color:#17263b;line-height:1.7;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:11px;border-bottom:1px solid #dce2eb;text-align:right}td:first-child,th:first-child{text-align:left}p{color:#4f6075}h1{font-size:29px}</style><h1>MedicalNER 实体与关系独立训练评估</h1>"
    page+=f'<p>开发验证 {len(evaluated_dev)}/294；人工论文 {len(evaluated_manual)}/20。两个独立LoRA，关系模型接收实体模型的真实预测。</p>'
    page+=html_table(table,['开发集','条数','实体P','实体R','实体F1','关系P','关系R','关系F1','实体完整率','两阶段完整率','schema合法率','原文依据合规率'])
    page+='<h2>人工20篇：三种参考集合</h2>'+html_table(manual_table,['参考集','实体数','关系数','实体F1','关系F1','schema不兼容参考边'])
    page+='<p>银标开发验证与多标注者测试分别报告。原词表、别名对齐、原始输出及过滤后结果均见metrics.json；不兼容参考边保留分母，失败不删除。用户指定旧LoRA尚待提供。</p></html>'
    (directory/'REPORT.html').write_text(page)
    with (directory/'metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['population','view','vocabulary','reference','n','entity_p','entity_r','entity_f1','relation_p','relation_r','relation_f1','complete_rate','entity_complete_rate','schema_valid_rate','grounding_valid_rate'])
        for view in ['raw_graph','filtered_graph']:
            for group,value in report['development'][view].items():writer.writerow(['dev',view,'schema_aligned',group,value['n'],*(value[metric][field] for metric in ['entity','relation'] for field in ['precision','recall','f1']),value['complete_rate'],value['entity_complete_rate'],value['schema_valid_rate'],value['grounding_valid_rate']])
            for vocabulary,criteria in report['manual'][view].items():
                for criterion,value in criteria.items():writer.writerow(['manual20',view,vocabulary,criterion,value['n'],*(value[metric][field] for metric in ['entity','relation'] for field in ['precision','recall','f1']),value['complete_rate'],value['entity_complete_rate'],value['schema_valid_rate'],value['grounding_valid_rate']])
    print(json.dumps({'status':report['status'],'development':len(evaluated_dev),'manual20':len(evaluated_manual)}),flush=True)


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path)
    main(parser.parse_args().directory)
