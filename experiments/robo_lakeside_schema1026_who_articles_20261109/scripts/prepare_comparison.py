"""Freeze 24 WHO + 24 article held-outs, stratified by reference length."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from build_combined import fingerprint, parse_target, sha256_file, write_json
from comparison_common import graph_counters, intrinsic_errors, source_context, graph_errors

import json

RUN = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((RUN / "data/balanced_sample_manifest.json").read_text())
    rows = {fingerprint(row): row for row in json.loads((RUN / "data/dev_balanced_8k.json").read_text())}
    train_groups = {item["group_id"] for item in manifest if item["split"] == "train"}
    seed, chosen = 20261109, {}
    for origin in ("who_icd11", "research_article"):
        eligible = sorted((item for item in manifest if item["split"] == "dev" and item["source_type"] == origin), key=lambda x: (x["target_tokens"], x["sample_id"]))
        bins = [eligible[len(eligible) * index // 4:len(eligible) * (index + 1) // 4] for index in range(4)]
        rng, used, selected = random.Random(seed), set(), []
        for index, candidates in enumerate(bins):
            candidates = list(candidates)
            rng.shuffle(candidates)
            accepted = 0
            for item in candidates:
                if item["group_id"] in used:
                    continue
                assert item["group_id"] not in train_groups
                used.add(item["group_id"])
                selected.append({**item, "target_length_quartile": index + 1})
                accepted += 1
                if accepted == 6:
                    break
            assert accepted == 6, (origin, index, accepted)
        rng.shuffle(selected)
        chosen[origin] = selected
    cases = []
    # Every batch of four has two WHO and two articles.
    for index in range(0, 24, 2):
        for origin in ("who_icd11", "research_article"):
            for meta in chosen[origin][index:index + 2]:
                row = rows[meta["sample_sha256"]]
                target = parse_target(row)
                assert not intrinsic_errors(target)
                assert not graph_errors(target, source_context(row))
                cases.append({"case_id": meta["sample_id"], "metadata": meta, "row": row})
    directory = RUN / "comparison"
    directory.mkdir(exist_ok=True)
    write_json(directory / "cases.json", cases)
    features = Counter(key for case in cases for key in graph_counters(parse_target(case["row"]))["entity"])
    report = {"seed": seed, "cases": len(cases), "origins": dict(Counter(case["metadata"]["source_type"] for case in cases)),
              "sampling": "6 examples from each reference-token-length quartile per origin; unique source groups; frozen before inference; no hard-length exclusion",
              "unique_groups": len({case["metadata"]["group_id"] for case in cases}), "train_group_overlap": 0,
              "cases_sha256": sha256_file(directory / "cases.json"), "dev_sha256": sha256_file(RUN / "data/dev_balanced_8k.json"),
              "reference_target_tokens": {"min": min(case["metadata"]["target_tokens"] for case in cases), "max": max(case["metadata"]["target_tokens"] for case in cases)},
              "labels": sorted({key[0] for key in features}),
              "reference_type": "cleaned silver annotations, not independently adjudicated clinical gold",
              "generation": {"batch_size": 4, "max_new_tokens": 4096, "max_batch_seconds": 120, "do_sample": False,
                             "enable_thinking": False, "quantization": "4-bit NF4 double quantization; BF16 compute", "same_new_schema_prompt": True},
              "scoring": "micro multiset entity(label, normalized name) and directed semantic-endpoint relation F1; raw and symmetrically legacy-aligned predicates; literal property names; invalid JSON counts as empty prediction; duplicate/dangling predictions penalized",
              "limitations": ["48-case pilot with 24 cases per origin", "new model is about half trained; old selected model completed 3 epochs", "new training includes articles and a revised schema, so this does not isolate one cause"]}
    write_json(directory / "EVALUATION_CONTRACT.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
