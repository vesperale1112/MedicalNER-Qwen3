"""Per-paper semantic consensus for all three supplied annotator exports."""
from collections import Counter
from copy import deepcopy
import itertools
import json

from common import RUN, sha, write_json
from semantic.protocol import normalize_name
from kg_agent.contracts import ONTOLOGY

NAMES = ('DHY', '标注员', '尤雅')


def entity_key(entity):
    return str(entity['label']), normalize_name(entity['name'])


def aligned_relation(source, label, target):
    if label in ('is_core_symptom_of','is_associated_symptom_of'):
        label='is_symptom_of'
    elif label=='required_for_diagnosis_of':label='required_for'
    elif label=='supports_diagnostic_criterion':label='supports_Diagnostic Criterion_of'
    elif label=='has_diagnostic_criterion' and source[0]=='Disease' and target[0]=='Diagnostic Criterion':
        source,target,label=target,source,'required_for'
    elif label=='rules_out' and source[0]==target[0]=='Disease':label='differentiates_from'
    elif label=='supports_diagnosis_of' and source[0]=='Symptom' and target[0]=='Disease':label='suggests'
    elif label=='causes' and source[0]=='Etiology' and target[0]=='Disease':label='contributes_to'
    return source,label,target


def atoms(graph, aligned=False):
    by_id={}
    for entity in graph['entities']:
        assert entity['id'] not in by_id,'Ambiguous human entity ID'
        by_id[entity['id']]=entity_key(entity)
    entities=set(by_id.values());relations=set()
    for edge in graph['relations']:
        source,target=by_id[edge['source']],by_id[edge['target']]
        triple=(source,str(edge['relation']),target)
        relations.add(aligned_relation(*triple) if aligned else triple)
    return entities,relations


def consensus(sets):
    a,b,c=sets
    return {'intersection_all':a&b&c,'union_pairwise_intersections':(a&b)|(a&c)|(b&c),'union_all':a|b|c}


def freeze_atoms(values):
    return [list(value) for value in sorted(values)]


def main():
    raw=RUN/'manual20/raw'
    files={name:next(raw.glob('MedicalNER_'+name+'_20articles*.json')) for name in NAMES}
    exports={name:json.loads(path.read_text()) for name,path in files.items()}
    records={name:{record['index']:record for record in export['records']} for name,export in exports.items()}
    indices=set(records[NAMES[0]])
    assert len(indices)==20 and all(set(value)==indices for value in records.values())
    allowed={(row['source_label'],row['relation'],target) for row in ONTOLOGY['source_relations'] for target in row['target_labels']}
    cases,counts,unsupported=[],{mode:Counter() for mode in ['native','schema_aligned']},Counter()
    for index in sorted(indices):
        source=records[NAMES[0]][index]
        assert all(records[name][index]['abstract']==source['abstract'] and records[name][index]['title']==source['title'] and records[name][index].get('doi','')==source.get('doi','') for name in NAMES)
        references={}
        for mode in ['native','schema_aligned']:
            annotated={name:atoms(records[name][index]['output'],mode=='schema_aligned') for name in NAMES}
            entity_sets=consensus([annotated[name][0] for name in NAMES])
            relation_sets=consensus([annotated[name][1] for name in NAMES])
            references[mode]={}
            for criterion in entity_sets:
                entity_values,relation_values=entity_sets[criterion],relation_sets[criterion]
                # A consensus edge's endpoints must be supplied by the same
                # minimum number of annotators as the edge itself.
                assert all(source_key in entity_values and target_key in entity_values for source_key,_,target_key in relation_values)
                invalid=[triple for triple in relation_values if (triple[0][0],triple[1],triple[2][0]) not in allowed]
                references[mode][criterion]={'entities':freeze_atoms(entity_values),'relations':freeze_atoms(relation_values),
                                              'reference_edges_outside_current_schema':freeze_atoms(invalid)}
                counts[mode][criterion+':entities']+=len(entity_values)
                counts[mode][criterion+':relations']+=len(relation_values)
                counts[mode][criterion+':outside_current_schema']+=len(invalid)
            if mode=='schema_aligned':
                unsupported.update((triple[0][0],triple[1],triple[2][0]) for triple in relation_sets['union_all'] if (triple[0][0],triple[1],triple[2][0]) not in allowed)
        user='Bibliographic metadata:\n'+json.dumps({'title':source['title'],'DOI':source.get('doi','')},ensure_ascii=False)+'\n\nAbstract:\n'+source['abstract']
        cases.append({'id':'manual:'+str(index),'source_type':'research_article','source_group_id':'manual:'+str(index),
                      'text':user,'metadata':{'source_type':'research_article','source_group_id':'manual:'+str(index)},
                      'source':{'index':index,'title':source['title'],'doi':source.get('doi',''),'abstract_sha256':sha(source['abstract'].encode())},
                      'references':references,'annotator_statuses':{name:records[name][index]['annotation']['status'] for name in NAMES},
                      'original_graphs':{name:records[name][index]['output'] for name in NAMES}})
    write_json(RUN/'manual20/REFERENCES.json',cases)
    report={'articles':20,'annotators':list(NAMES),'source_files_sha256':{name:sha(path.read_bytes()) for name,path in files.items()},
            'reference_sha256':sha((RUN/'manual20/REFERENCES.json').read_bytes()),
            'formulas':{'intersection_all':'A ∩ B ∩ C','union_pairwise_intersections':'(A ∩ B) ∪ (A ∩ C) ∪ (B ∩ C), supported by at least two annotators','union_all':'A ∪ B ∪ C'},
            'entity_identity':'literal label plus NFKC/casefold/whitespace-normalized complete name; properties remain in original graphs and are outside entity-set consensus; no fuzzy clinical synonym merging',
            'relation_identity':'directed semantic endpoint keys plus literal relation label; evidence wording is separate from edge consensus',
            'aggregation':'compute sets independently within each of the same 20 papers, then micro aggregate',
            'counts':{mode:dict(value) for mode,value in counts.items()},'schema_aligned_unmapped_signatures':[{'signature':list(key),'count':value} for key,value in unsupported.most_common()],
            'reference_policy':'All three exports retained as explicitly requested, including the export marked in_progress. Native and conservative alias-aligned reference sets both saved; unmapped edges remain in full denominators. No clinical direction or indication is guessed.',
            'old_schema_source':exports[NAMES[0]]['schema'],'current_schema_version':ONTOLOGY['version']}
    write_json(RUN/'manual20/REFERENCE_CONTRACT.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
