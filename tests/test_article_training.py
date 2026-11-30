from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from kg_lora.article_training import identity_keys,split_groups,token_lengths,training_row


class ArticleTrainingTests(unittest.TestCase):
    def test_output_only_sharegpt_matches_previous_format_and_keeps_source_text(self):
        a={'title':'An article','doi':'10.123/a','disease_codes':['F32'],
           'abstract':'Predominantly affects pregnancy outcomes; no benefit was found.'}
        graph={'entities':[],'relations':[]};row=training_row(a,graph)
        self.assertEqual(set(row),{'messages'})
        self.assertEqual([m['role'] for m in row['messages']],['system','user','assistant'])
        self.assertNotIn('<think>',row['messages'][-1]['content'])
        target=row['messages'][-1]['content']
        self.assertEqual(json.loads(target[len('<output>\n'):-len('\n</output>')]),graph)
        self.assertTrue(row['messages'][1]['content'].endswith(a['abstract']))
        self.assertNotIn('F32',row['messages'][1]['content'])
        self.assertIn('pregnancy',row['messages'][1]['content'])

    def test_doi_title_abstract_and_trial_links_cannot_leak_between_splits(self):
        def rec(i,title,abstract,doi=''):
            return {'article_index':i,'article':{'title':title,'abstract':abstract,'doi':doi}}
        records=[rec(0,'First study of mental health outcomes','Protocol alpha NCT12345678','10.1/a'),
                 rec(1,'An alternate title for the same report','Different abstract','https://doi.org/10.1/a'),
                 rec(2,'A separate registration report','NCT12345678 protocol beta'),
                 rec(3,'Independent trial of another treatment','Independent abstract NCT87654321')]
        assignments,audit=split_groups(records,.25,42)
        self.assertEqual(assignments[0],assignments[1])
        self.assertEqual(assignments[0],assignments[2])
        self.assertNotEqual(assignments[0],assignments[3])
        self.assertEqual(audit['shared_identity_keys'],[])
        self.assertEqual(len(audit['group_ids']),4)

    def test_split_is_reproducible_without_dropping_any_article(self):
        records=[{'article_index':i,'article':{'title':f'Unique clinical research article {i}',
                  'abstract':f'Complete abstract {i}','doi':''}} for i in range(30)]
        first,a=split_groups(records,.1,42);second,b=split_groups(records,.1,42)
        self.assertEqual(first,second)
        self.assertEqual(set(first),set(range(30)))
        self.assertEqual(sum(v=='dev' for v in first.values()),3)

    def test_token_audit_counts_input_ids_not_encoding_dictionary_keys(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                return 'abcde' if len(messages)==3 else 'abc'
            def __call__(self,text,**kwargs):
                return {'input_ids':list(range(len(text))),'attention_mask':[1]*len(text)}
        row={'messages':[{'role':'system','content':'s'},{'role':'user','content':'u'},
                         {'role':'assistant','content':'1234567'}]}
        self.assertEqual(token_lengths(Tokenizer(),row),(5,3,7))


if __name__=='__main__':unittest.main()
