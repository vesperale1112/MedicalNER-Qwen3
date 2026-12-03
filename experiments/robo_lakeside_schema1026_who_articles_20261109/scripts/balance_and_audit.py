"""Audit actual LLaMA-Factory lengths, then make a unique-sample 1:1 pilot."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

from build_combined import fingerprint, parse_target, sha256_file, write_json

RUN = Path(__file__).resolve().parents[1]


def graph_features(row):
    graph = parse_target(row)
    labels = {entity["id"]: entity["label"] for entity in graph["entities"]}
    result = {"node:" + label for label in labels.values()}
    result.update("edge:" + "|".join((labels[r["source"]], r["relation"], labels[r["target"]])) for r in graph["relations"])
    return result


def select_articles(candidates, count, seed):
    """Cover rare schema features, then draw different paper/trial groups."""
    if count > len({record["meta"]["group_id"] for record in candidates}):
        raise ValueError("not enough different eligible article groups for a 1:1 draw")
    ordered = list(candidates)
    random.Random(seed).shuffle(ordered)
    feature_sets = [graph_features(record["row"]) for record in ordered]
    frequency = collections.Counter(feature for features in feature_sets for feature in features)
    missing = set(frequency)
    chosen, used_groups, used_indices = [], set(), set()
    while missing and len(chosen) < count:
        best, best_score = None, 0
        for index, record in enumerate(ordered):
            if record["meta"]["group_id"] in used_groups:
                continue
            score = sum(1 / frequency[feature] for feature in sorted(feature_sets[index] & missing))
            if score > best_score:
                best, best_score = index, score
        if best is None:
            break
        record = ordered[best]
        chosen.append(record)
        used_indices.add(best)
        used_groups.add(record["meta"]["group_id"])
        missing -= feature_sets[best]
    for index, record in enumerate(ordered):
        if len(chosen) == count:
            break
        if index not in used_indices and record["meta"]["group_id"] not in used_groups:
            chosen.append(record)
            used_groups.add(record["meta"]["group_id"])
    assert len(chosen) == count
    covered = set().union(*(graph_features(record["row"]) for record in chosen))
    return chosen, {"available_features": sorted(frequency), "selected_features": sorted(covered), "uncovered_features": sorted(set(frequency) - covered)}


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    percentile = lambda p: ordered[round((len(ordered) - 1) * p)]
    return {"count": len(ordered), "min": ordered[0], "median": percentile(.5), "p95": percentile(.95), "p99": percentile(.99), "max": ordered[-1]}


def main(args):
    import importlib.metadata
    from transformers import AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments

    data = RUN / "data"
    assembly = json.loads((data / "training_manifest.json").read_text())
    assert sha256_file(data / "train.json") == assembly["train_sha256"]
    assert sha256_file(data / "dev.json") == assembly["dev_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True, trust_remote_code=False)
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="qwen3", enable_thinking=False, cutoff_len=args.cutoff))
    manifest = json.loads((data / "sample_manifest.json").read_text())
    metadata = {entry["sample_sha256"]: entry for entry in manifest}
    candidates, overlength, lengths = {}, [], []
    summaries = {}
    for split in ("train", "dev"):
        candidates[split] = {"who_icd11": [], "research_article": []}
        rows = json.loads((data / (split + ".json")).read_text())
        for index, row in enumerate(rows):
            digest = fingerprint(row)
            meta = metadata[digest]
            assert meta["split"] == split
            messages = row["messages"]
            prompt_ids, response_ids = template.encode_oneturn(tokenizer, messages[1:], system=messages[0]["content"])
            total = len(prompt_ids) + len(response_ids)
            item = {**meta, "total_tokens": total, "prompt_tokens": len(prompt_ids), "target_tokens": len(response_ids)}
            lengths.append(item)
            # The complete target is encoded above; there is no truncation path.
            if total > args.cutoff:
                overlength.append(item)
            else:
                candidates[split][meta["source_type"]].append({"row": row, "meta": item})
            if (index + 1) % 500 == 0:
                print(json.dumps({"stage": "actual_template_length_audit", "split": split, "processed": index + 1}), flush=True)
        for origin in ("who_icd11", "research_article"):
            summaries[split + ":" + origin] = distribution([item["total_tokens"] for item in lengths if item["split"] == split and item["source_type"] == origin])

    selected_metadata, coverage = [], {}
    counts, duplicates = {}, {}
    groups = {"train": set(), "dev": set()}
    all_selected_hashes = {"train": set(), "dev": set()}
    for split in ("train", "dev"):
        unique_who = {}
        for record in candidates[split]["who_icd11"]:
            unique_who.setdefault(record["meta"]["sample_sha256"], record)
        who = list(unique_who.values())
        duplicates[split] = len(candidates[split]["who_icd11"]) - len(who)
        papers, features = select_articles(candidates[split]["research_article"], len(who), args.seed + (split == "dev"))
        coverage[split] = features
        assert not features["uncovered_features"], "pilot omitted an available node/relation label pair"
        combined = who + papers
        random.Random(args.seed).shuffle(combined)
        write_json(data / (split + "_balanced_8k.json"), [record["row"] for record in combined])
        write_json(data / (split + "_who_8k.json"), [record["row"] for record in who])
        write_json(data / (split + "_articles_selected_8k.json"), [record["row"] for record in papers])
        write_json(data / (split + "_articles_full_8k.json"), [record["row"] for record in candidates[split]["research_article"]])
        for record in combined:
            selected_metadata.append(record["meta"])
            groups[split].add(record["meta"]["group_id"])
            all_selected_hashes[split].add(record["meta"]["sample_sha256"])
        counts[split] = {"who": len(who), "articles": len(papers), "total": len(combined), "who_target_tokens": sum(r["meta"]["target_tokens"] for r in who), "article_target_tokens": sum(r["meta"]["target_tokens"] for r in papers)}
    assert not (groups["train"] & groups["dev"])
    assert not (all_selected_hashes["train"] & all_selected_hashes["dev"])
    registry = json.loads((data / "dataset_info.json").read_text())
    for split in ("train", "dev"):
        for kind in ("balanced", "who", "articles_selected", "articles_full"):
            name = f"medicalner_{kind}_schema1026_{split}"
            registry[name] = {"file_name": f"{split}_{kind}_8k.json", "formatting": "sharegpt", "columns": {"messages": "messages"}, "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}}
    write_json(data / "dataset_info.json", registry)
    write_json(data / "balanced_sample_manifest.json", selected_metadata)
    write_json(RUN / "reports/lengths_all_samples.json", lengths)
    write_json(RUN / "reports/overlength_8k_manifest.json", overlength)
    # A small smoke set includes the longest WHO and selected article examples.
    worst = []
    for origin in ("who_icd11", "research_article"):
        records = candidates["train"][origin]
        worst.append(max(records, key=lambda r: r["meta"]["total_tokens"])["row"])
    write_json(data / "smoke_longest_8k.json", [worst[0], worst[0], worst[1], worst[1]])
    registry["medicalner_schema1026_longest_smoke"] = {**registry["medicalner_balanced_schema1026_train"], "file_name": "smoke_longest_8k.json"}
    write_json(data / "dataset_info.json", registry)
    report = {"cutoff_len": args.cutoff, "length_method": "actual LLaMA-Factory qwen3 template encode_oneturn; enable_thinking=False; complete prompt and target", "transformers": importlib.metadata.version("transformers"), "llamafactory": importlib.metadata.version("llamafactory"), "tokenizer": str(args.tokenizer), "counts": counts, "source_sample_ratio": "WHO:articles = 1:1", "sampling": "all eligible unique WHO samples, equal number of different article/trial groups; rare schema feature coverage then seeded draw", "seed": args.seed, "repeated_who_samples": 0, "new_identical_who_duplicates_removed": duplicates, "all_candidate_length_distributions": summaries, "selected_length_distributions": {split: distribution([item["total_tokens"] for item in selected_metadata if item["split"] == split]) for split in ("train", "dev")}, "overlength_samples_quarantined_without_truncation": len(overlength), "overlength_by_origin_and_split": dict(collections.Counter(item["split"] + ":" + item["source_type"] for item in overlength)), "source_groups_shared_between_train_dev": 0, "identical_samples_shared_between_train_dev": 0, "feature_coverage": coverage, "train_balanced_sha256": sha256_file(data / "train_balanced_8k.json"), "dev_balanced_sha256": sha256_file(data / "dev_balanced_8k.json"), "supervised_json_targets_truncated": 0}
    write_json(data / "balanced_training_manifest.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "feature_coverage"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cutoff", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
