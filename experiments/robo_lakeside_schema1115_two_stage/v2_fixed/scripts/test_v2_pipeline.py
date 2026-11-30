"""Unit & integrity checks for v2_fixed data, training contract, and runtime fixes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

V2_ROOT = Path(__file__).resolve().parents[1]
EXP1115 = V2_ROOT.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_ROOT / "implementation/agent"
if not AGENT.exists():
    AGENT = V2_ROOT.parents[2] / "agent"
sys.path.insert(0, str(AGENT))

from semantic import protocol as p
from semantic.data import encode_row, sha, validate_row
from semantic.runtime import run_documents


def test_single_entity_short_circuit():
    """When Stage 1 returns <= 1 entity, Stage 2 must be skipped cleanly with complete=True."""
    class DummyGen:
        receipts = {"entities": {"variant": "short_source_complete_windows", "data_sha256": "0" * 64}}
        def __init__(self):
            self.calls = []
        def generate_many(self, prompts, stage, *, deadline=None):
            self.calls.append(stage)
            if stage == "entities":
                return [{"completion_text": "Disease\tDepression\tDepression\n",
                         "trace": {"complete": True, "eos_observed": True, "budget_exhausted": False,
                                   "deadline_exhausted": False, "error": None}}]
            raise AssertionError("Relation stage should NOT be called for single-entity input!")

    gen = DummyGen()
    docs = [{"id": "doc1", "text": "Depression is common.", "metadata": {"source_type": "who_icd11"}}]
    out = run_documents(docs, gen, variant="short_canonical", entity_variant="short_source",
                        short_chars=3200, overlap=600, mode="live")
    assert gen.calls == ["entities"], f"Expected only entities call, got {gen.calls}"
    assert out[0]["trace"]["generation_complete"] is True
    assert out[0]["trace"]["entity_complete"] is True
    assert len(out[0]["filtered_graph"]["entities"]) == 1
    assert out[0]["filtered_graph"]["relations"] == []
    print("[PASS] single-entity short-circuit verified")


def test_dataset_zero_leakage_and_encoding():
    from transformers import AutoTokenizer

    cases = json.loads((EXP1115 / "long_tail/evaluation/cases.json").read_text(encoding="utf-8"))
    eval_groups = {str(v["metadata"].get("source_group_id")) for v in cases.values() if v["metadata"].get("source_group_id")}
    eval_ids = set(cases.keys())

    tok = AutoTokenizer.from_pretrained(WORKSPACE / "models/Qwen3-8B", local_files_only=True)
    manifest = json.loads((V2_ROOT / "data/STAGE_RELEASE.json").read_text(encoding="utf-8"))

    for stage in ("entities", "relations"):
        path = V2_ROOT / "data" / manifest["stages"][stage]["file"]
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        train_groups = {str(r["group_id"]) for r in rows}
        train_samples = {r["source_sample_id"] for r in rows}
        overlap_g = train_groups & eval_groups
        overlap_s = train_samples & eval_ids
        assert not overlap_g, f"Group leakage in {stage}: {list(overlap_g)[:5]}"
        assert not overlap_s, f"Sample leakage in {stage}: {list(overlap_s)[:5]}"

        # Test encode_row on a positive row and (for relations) an empty row
        pos_row = next(r for r in rows if r["target_count"] > 0)
        enc = encode_row(pos_row, tok, manifest["cutoff_len"])
        assert enc["input_ids"][-1] == tok.eos_token_id
        assert enc["labels"][-1] == tok.eos_token_id
        assert enc["labels"][0] == -100

        if stage == "relations":
            emp_row = next(r for r in rows if r["target_count"] == 0)
            enc_e = encode_row(emp_row, tok, manifest["cutoff_len"])
            assert enc_e["input_ids"][-1] == tok.eos_token_id
            assert enc_e["labels"][-1] == tok.eos_token_id
            assert sum(x != -100 for x in enc_e["labels"]) == 1, "Empty row should supervise ONLY EOS!"
        print(f"[PASS] {stage}: {len(rows)} rows, 0 leakage vs 96 eval cases, encoding verified")


if __name__ == "__main__":
    test_single_entity_short_circuit()
    test_dataset_zero_leakage_and_encoding()
