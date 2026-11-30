"""Freeze all balanced held-outs while preserving the existing pilot batches."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from build_combined import fingerprint, parse_target, sha256_file, write_json
from comparison_common import graph_errors, intrinsic_errors, source_context

RUN = Path(__file__).resolve().parents[1]


def main():
    training = json.loads((RUN / "TRAINING_CONTRACT.json").read_text())
    assert sha256_file(RUN / training["dev_file"]) == training["dev_sha256"]
    pilot = json.loads((RUN / "comparison/cases.json").read_text())
    pilot_contract = json.loads((RUN / "comparison/EVALUATION_CONTRACT.json").read_text())
    assert sha256_file(RUN / "comparison/cases.json") == pilot_contract["cases_sha256"]
    manifest = json.loads((RUN / "data/balanced_sample_manifest.json").read_text())
    train_groups = {item["group_id"] for item in manifest if item["split"] == "train"}
    metadata = {item["sample_sha256"]: item for item in manifest if item["split"] == "dev"}
    rows = json.loads((RUN / training["dev_file"]).read_text())
    all_cases = [{"case_id": metadata[fingerprint(row)]["sample_id"], "metadata": metadata[fingerprint(row)], "row": row} for row in rows]
    by_id = {case["case_id"]: case for case in all_cases}
    assert len(by_id) == len(rows) == 294
    for case in pilot:
        assert fingerprint(by_id[case["case_id"]]["row"]) == fingerprint(case["row"])
    pilot_ids = {case["case_id"] for case in pilot}
    rest = {origin: [case for case in all_cases if case["case_id"] not in pilot_ids and case["metadata"]["source_type"] == origin] for origin in ("who_icd11", "research_article")}
    for cases in rest.values():
        cases.sort(key=lambda case: case["case_id"])
    assert len(rest["who_icd11"]) == len(rest["research_article"]) == 123
    cases = list(pilot)
    for offset in range(0, 123, 2):
        cases.extend(rest["who_icd11"][offset:offset + 2])
        cases.extend(rest["research_article"][offset:offset + 2])
    assert len(cases) == 294 and len({case["case_id"] for case in cases}) == 294
    assert cases[:48] == pilot
    for case in cases:
        assert case["metadata"]["group_id"] not in train_groups
        target = parse_target(case["row"])
        assert not intrinsic_errors(target), case["case_id"]
        assert not graph_errors(target, source_context(case["row"])), case["case_id"]
    directory = RUN / "full_evaluation"
    directory.mkdir(exist_ok=True)
    write_json(directory / "cases.json", cases)
    settings = pilot_contract["generation"]
    contract = {"cases": len(cases), "origins": dict(Counter(case["metadata"]["source_type"] for case in cases)),
                "cases_sha256": sha256_file(directory / "cases.json"), "dev_sha256": training["dev_sha256"],
                "pilot_cases_sha256": pilot_contract["cases_sha256"], "pilot_case_ids": [case["case_id"] for case in pilot],
                "first_48_cases_and_batch_neighbors_equal_original_pilot": True,
                "sharding": "whole consecutive batches assigned modulo 2; each GPU receives 37 batches; never split a pilot batch",
                "generation": settings, "train_group_overlap": 0,
                "unique_source_groups": len({case["metadata"]["group_id"] for case in cases}),
                "reference_target_tokens_max": max(case["metadata"]["target_tokens"] for case in cases),
                "reference_type": "cleaned silver annotations, not independently adjudicated clinical gold",
                "scope": "all 294 balanced dev cases; dev loss was used for checkpoint selection, so this is development validation, not an untouched test set",
                "scoring": pilot_contract["scoring"], "external_api_requests": 0}
    write_json(directory / "EVALUATION_CONTRACT.json", contract)
    authorization = {"user_instruction": "你继续训吧，改到明天晚上了，你今天把这个训练出来，然后推理出来看看结果",
                     "instruction_date": "2026-11-09", "report_date": "2026-11-10 evening Asia/Taipei",
                     "resume_after_halfway_comparison": True, "continue_to_original_total_steps": 504,
                     "epochs": 3, "train_sample_ratio": "WHO:articles=1:1", "cutoff_len": 8192,
                     "final_inference_cases": 294, "supersedes_prior_no_automatic_resume": True}
    write_json(directory / "CONTINUATION_AUTHORIZATION.json", authorization)
    print(json.dumps({**authorization, "case_counts": contract["origins"], "cases_sha256": contract["cases_sha256"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
