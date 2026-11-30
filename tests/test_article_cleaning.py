from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from kg_lora.article_cleaning import (
    apply_review,canonical_ids,clearly_negative_indication,exact_source_form,
    graph_errors,normalize_graph,
)


class ArticleCleaningTests(unittest.TestCase):
    def setUp(self):
        self.article={'title':'Trial','doi':'','abstract':'Drug at 50 mg or 100 mg is being tested for depression. placebo. Drug was ineffective for depression.'}

    def test_format_realign_does_not_paraphrase_or_expand(self):
        self.assertEqual(exact_source_form('DRUG','Drug at 50 mg'),'Drug')
        self.assertEqual(exact_source_form('50  mg','50 mg'),'50 mg')
        self.assertIsNone(exact_source_form('major depressive disorder','MDD'))
        self.assertIsNone(exact_source_form('drug','Drug and DRUG'))

    def test_duplicate_merge_preserves_dose_arms_and_rewires_relations(self):
        g={'entities':[{'id':'D9','label':'Disease','name':'depression','properties':{}},
                       {'id':'M8','label':'Medication','name':'Drug','properties':{'Dose':'50 mg'}},
                       {'id':'M9','label':'Medication','name':'Drug','properties':{'Dose':'50 mg'}},
                       {'id':'M10','label':'Medication','name':'Drug','properties':{'Dose':'100 mg'}}],
           'relations':[{'source':'M9','target':'D9','relation':'investigational_treatment_for','evidence':'Drug at 50 mg or 100 mg is being tested for depression.'}]}
        before=copy.deepcopy(g);clean,actions=normalize_graph(g,self.article)
        self.assertEqual(g,before)
        self.assertEqual(len(clean['entities']),3)
        self.assertEqual(clean['relations'][0]['source'],'M8')
        self.assertEqual({e['properties'].get('Dose') for e in clean['entities'] if e['label']=='Medication'},{'50 mg','100 mg'})
        self.assertEqual(sum(a['kind']=='merge_identical_entity' for a in actions),1)
        remapped=canonical_ids(clean)
        self.assertEqual(remapped['relations'][0]['source'],'M1')
        self.assertEqual(graph_errors(remapped,self.article),[])

    def test_negative_effect_removed_but_mixed_outcome_sent_to_reviewer(self):
        self.assertTrue(clearly_negative_indication('The intervention was ineffective and might aggravate symptoms.'))
        self.assertTrue(clearly_negative_indication('There are no substantive, meaningful benefits.'))
        self.assertFalse(clearly_negative_indication('Drug improved ADHD symptoms but did not improve retention.'))
        g={'entities':[{'id':'M1','label':'Medication','name':'Drug','properties':{}},
                       {'id':'D1','label':'Disease','name':'depression','properties':{}}],
           'relations':[{'source':'M1','target':'D1','relation':'therapeutically_indicated_for','evidence':'Drug was ineffective for depression.'}]}
        clean,actions=normalize_graph(g,self.article)
        self.assertEqual(clean['relations'],[])
        self.assertIn('remove_negative_indication',[a['kind'] for a in actions])

    def test_wrong_route_placebo_trial_design_and_self_loop_are_audited(self):
        a={'title':'Trial','doi':'','abstract':'Drug or placebo for 12 weeks in a randomized controlled trial for depression.'}
        g={'entities':[{'id':'M1','label':'Medication','name':'Drug','properties':{'Administration Route':'for 12 weeks'}},
                       {'id':'M2','label':'Medication','name':'placebo','properties':{}},
                       {'id':'TP1','label':'Treatment Plan','name':'randomized controlled trial','properties':{}},
                       {'id':'D1','label':'Disease','name':'depression','properties':{}}],
           'relations':[{'source':'M1','target':'M1','relation':'interacts_with','evidence':a['abstract']},
                        {'source':'TP1','target':'M2','relation':'consists_of_medication','evidence':a['abstract']}]}
        clean,actions=normalize_graph(g,a)
        self.assertEqual(len(clean['entities']),2)
        self.assertEqual(clean['relations'],[])
        self.assertEqual(clean['entities'][0]['properties'],{})
        self.assertTrue({'remove_non_route_property','remove_placebo_control_entity','remove_study_design_entity','remove_self_relation'} <= {v['kind'] for v in actions})

    def test_relation_identity_guard_rejects_wrong_index_edit(self):
        g={'entities':[],'relations':[{'source':'M1','target':'D1','relation':'investigational_treatment_for','evidence':'x'}]}
        patch={'operations':[{'op':'drop_relation','index':0,'expected_source':'M2','expected_target':'D1','expected_relation':'investigational_treatment_for','reason':'x'}],
               'needs_review':False,'review_reason':None}
        with self.assertRaisesRegex(ValueError,'identity guard'):apply_review(g,patch)
        self.assertEqual(len(g['relations']),1)

    def test_relabel_and_property_repair_never_mutate_the_original(self):
        g={'entities':[{'id':'S1','label':'Symptom','name':'memory','properties':{'Name':'memory'}}],'relations':[]}
        patch={'operations':[{'op':'relabel_entity','entity_id':'S1','value':'Assessment Dimension','reason':'dimension'}],
               'needs_review':False,'review_reason':None}
        fixed,_=apply_review(g,patch)
        self.assertEqual(fixed['entities'][0]['label'],'Assessment Dimension')
        self.assertEqual(g['entities'][0]['label'],'Symptom')

    def test_unique_exact_triple_repairs_an_off_by_one_index(self):
        first={'source':'S1','target':'D1','relation':'is_symptom_of','evidence':'symptom'}
        second={'source':'M1','target':'D1','relation':'therapeutically_indicated_for','evidence':'no benefit'}
        g={'entities':[],'relations':[first,second]}
        patch={'operations':[{'op':'drop_relation','index':0,'expected_source':'M1','expected_target':'D1','expected_relation':'therapeutically_indicated_for','reason':'negated_or_null'}],
               'needs_review':False,'review_reason':None}
        fixed,audit=apply_review(g,patch)
        self.assertEqual(fixed['relations'],[first])
        self.assertEqual(audit[0]['index'],1)
        self.assertEqual(audit[0]['reference_alignment']['model_requested_index'],0)
        self.assertEqual(patch['operations'][0]['index'],0)

    def test_ambiguous_triple_never_repairs_a_wrong_index(self):
        g={'entities':[],'relations':[{'source':'S1','target':'D1','relation':'is_symptom_of','evidence':'a'},
             {'source':'M1','target':'D1','relation':'therapeutically_indicated_for','evidence':'b'},
             {'source':'M1','target':'D1','relation':'therapeutically_indicated_for','evidence':'c'}]}
        patch={'operations':[{'op':'drop_relation','index':0,'expected_source':'M1','expected_target':'D1','expected_relation':'therapeutically_indicated_for'}],
               'needs_review':False,'review_reason':None}
        with self.assertRaisesRegex(ValueError,'identity guard'):apply_review(g,patch)


if __name__=='__main__':unittest.main()
