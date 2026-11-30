"""Check scorer mistakes which would change the old/new comparison."""
import copy
import tempfile
import unittest
from pathlib import Path

from comparison_common import canonical_relation, complete_jsonl_records, counts, graph_counters, intrinsic_errors, parse_response


def graph():
    return {"entities": [{"id": "a", "label": "Symptom", "name": "Pain", "properties": {}},
                         {"id": "b", "label": "Disease", "name": "Disorder", "properties": {}}],
            "relations": [{"source": "a", "target": "b", "relation": "is_symptom_of", "evidence": "Pain in Disorder"}]}


class ScoringTests(unittest.TestCase):
    def test_concurrent_reader_ignores_partial_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "stream.jsonl"
            path.write_bytes(b'{"case_id":"ok"}\n{"case_id":"incomplete')
            self.assertEqual(complete_jsonl_records(path), [{"case_id": "ok"}])

    def test_id_permutation_does_not_change_score(self):
        a, b = graph(), graph()
        b["entities"][0]["id"], b["entities"][1]["id"] = "D98", "S17"
        b["relations"][0].update(source="D98", target="S17")
        self.assertEqual(graph_counters(a), graph_counters(b))

    def test_alias_mapping_is_symmetric_and_raw_stays_literal(self):
        a, b = graph(), graph()
        b["relations"][0]["relation"] = "is_core_symptom_of"
        self.assertNotEqual(graph_counters(a)["relation_raw"], graph_counters(b)["relation_raw"])
        self.assertEqual(graph_counters(a)["relation_aligned"], graph_counters(b)["relation_aligned"])
        self.assertTrue(intrinsic_errors(b))

    def test_reversed_edges_do_not_match(self):
        a, b = graph(), graph()
        b["relations"][0].update(source="b", target="a")
        self.assertEqual(counts(graph_counters(a)["relation_aligned"], graph_counters(b)["relation_aligned"]), dict(tp=0, fp=1, fn=1))

    def test_incomplete_json_is_not_repaired_and_counts_misses(self):
        parsed, wrapped, error = parse_response('<output>{"entities":[')
        self.assertIsNone(parsed)
        self.assertFalse(wrapped)
        self.assertTrue(error)
        self.assertEqual(counts(graph_counters(graph())["relation_raw"], graph_counters(parsed)["relation_raw"]), dict(tp=0, fp=0, fn=1))

    def test_duplicate_ids_cannot_accidentally_score_relation(self):
        b = graph()
        b["entities"].append(copy.deepcopy(b["entities"][0]))
        self.assertTrue(intrinsic_errors(b))
        self.assertEqual(counts(graph_counters(graph())["relation_raw"], graph_counters(b)["relation_raw"])["tp"], 0)

    def test_unrepresentable_causal_edge_is_not_erased(self):
        source, target = ("Disease", "a"), ("Disease", "b")
        self.assertEqual(canonical_relation(source, "causes", target), (source, "causes", target))

    def test_criterion_inverse_requires_valid_domain(self):
        a, b = ("Disease", "a"), ("Diagnostic Criterion", "b")
        self.assertEqual(canonical_relation(a, "has_diagnostic_criterion", b), (b, "required_for", a))
        self.assertEqual(canonical_relation(a, "has_diagnostic_criterion", a), (a, "has_diagnostic_criterion", a))


if __name__ == "__main__":
    unittest.main()
