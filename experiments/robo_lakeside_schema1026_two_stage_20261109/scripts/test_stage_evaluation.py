"""Tests for consensus, direction and separate entity/relation failure scoring."""
import unittest

from build_manual_references import atoms,consensus,aligned_relation
from score_stages import evaluate,thaw_relations,graph_quality,evidence_grounded,aggregate
from semantic.runtime import decode_completion


def sample():
    return {'entities':[{'id':'1','label':'Symptom','name':'Pain'},{'id':'2','label':'Disease','name':'Disorder'}],
            'relations':[{'source':'1','target':'2','relation':'is_symptom_of','evidence':'Pain in disorder'}]}


class StageEvaluationTests(unittest.TestCase):
    def test_at_least_two_is_pair_intersection_union(self):
        sets=[{'x','a','b'},{'x','a','c'},{'x','b','d'}]
        result=consensus(sets)
        self.assertEqual(result['intersection_all'],{'x'})
        self.assertEqual(result['union_pairwise_intersections'],{'x','a','b'})
        self.assertEqual(result['union_all'],{'x','a','b','c','d'})

    def test_arbitrary_ids_do_not_change_human_agreement(self):
        a,b=sample(),sample()
        b['entities'][0]['id']='M999';b['entities'][1]['id']='PT1'
        b['relations'][0].update(source='M999',target='PT1')
        self.assertEqual(atoms(a),atoms(b))

    def test_relation_failure_does_not_erase_successful_entity_score(self):
        value=evaluate(sample(),sample(),False,entity_complete=True,invalid_relations=2)
        self.assertEqual(value['entity'],{'tp':2,'fp':0,'fn':0})
        self.assertEqual(value['relation'],{'tp':0,'fp':2,'fn':1})

    def test_reverse_direction_remains_wrong(self):
        a,b=sample(),sample();b['relations'][0].update(source='2',target='1')
        value=evaluate(a,b,True)
        self.assertEqual(value['relation'],{'tp':0,'fp':1,'fn':1})

    def test_only_declared_legacy_aliases_are_aligned(self):
        source,target=('Medication','drug'),('Disease','disease')
        self.assertEqual(aligned_relation(source,'recommended_for',target),(source,'recommended_for',target))
        a,b=sample(),sample();b['relations'][0]['relation']='is_core_symptom_of'
        self.assertNotEqual(atoms(a),atoms(b))
        self.assertEqual(atoms(a,True),atoms(b,True))

    def test_frozen_json_relations_recover_hashable_semantic_keys(self):
        value=[[['Symptom','pain'],'is_symptom_of',['Disease','disorder']]]
        self.assertEqual(thaw_relations(value),{(('Symptom','pain'),'is_symptom_of',('Disease','disorder'))})

    def test_repository_merged_evidence_lists_and_legacy_strings(self):
        graph=sample()
        graph['relations'][0]['evidence']=['Pain in disorder','Pain']
        self.assertTrue(graph_quality(graph,'Pain in disorder')['grounding_valid'])
        graph['relations'][0]['evidence_texts']=[['Pain in disorder'],['Pain']]
        self.assertTrue(graph_quality(graph,'Pain in disorder')['grounding_valid'])
        graph['relations'][0]['evidence_texts']=[['Pain in disorder'],['invented quote']]
        self.assertFalse(graph_quality(graph,'Pain in disorder')['grounding_valid'])

    def test_missing_or_nontext_evidence_is_not_grounded(self):
        for evidence in [None,[],[[]],[''],[{'text':'Pain'}],17]:
            with self.subTest(evidence=evidence):
                self.assertFalse(evidence_grounded(evidence,'Pain in disorder'))

    def test_aggregate_distinguishes_entity_and_relation_completion(self):
        row=evaluate(sample(),sample(),False,entity_complete=True)
        result=aggregate([row])
        self.assertEqual(result['entity_complete_rate'],1.)
        self.assertEqual(result['complete_rate'],0.)

    def test_finished_sequence_survives_another_sequence_batch_timeout(self):
        class Tokenizer:
            eos_token_id=2
            pad_token_id=0
            def decode(self,ids,**kwargs):return 'Pain'
        value=decode_completion(Tokenizer(),[8,2,0,0],max_new_tokens=4,deadline_exhausted=True)['trace']
        self.assertTrue(value['complete'])
        self.assertTrue(value['batch_deadline_exhausted'])
        self.assertFalse(value['deadline_exhausted'])

    def test_unfinished_sequence_at_deadline_remains_failed(self):
        class Tokenizer:
            eos_token_id=2
            pad_token_id=0
            def decode(self,ids,**kwargs):return 'Pain'
        value=decode_completion(Tokenizer(),[8,8],max_new_tokens=4,deadline_exhausted=True)['trace']
        self.assertFalse(value['complete'])
        self.assertEqual(value['error'],'deadline_exhausted')

    def test_tokens_after_eos_remain_failed_even_at_batch_deadline(self):
        class Tokenizer:
            eos_token_id=2
            pad_token_id=0
            def decode(self,ids,**kwargs):return 'Pain'
        value=decode_completion(Tokenizer(),[8,2,8],max_new_tokens=4,deadline_exhausted=True)['trace']
        self.assertFalse(value['complete'])
        self.assertEqual(value['error'],'tokens_after_eos')


if __name__=='__main__':unittest.main()
