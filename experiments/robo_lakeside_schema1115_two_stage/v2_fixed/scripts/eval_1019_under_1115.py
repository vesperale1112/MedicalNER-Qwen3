"""Evaluate the archived 2026-10-19 LoRA pair under fixed latest Schema 1115 and compare against 1026, 1115 v1, and 1115 v2_fixed."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

V2_ROOT = Path(__file__).resolve().parents[1]
EXP1115 = V2_ROOT.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_ROOT / "implementation/agent"
if not AGENT.exists():
    AGENT = EXP1115.parents[1] / "agent"
OLD_SCRIPTS = EXP1115 / "scripts"
BACKUP_1019 = WORKSPACE / "outputs/medicalner-lora-20261019_unpacked/medicalner-lora-20261019"
ADAPTERS_1019 = {
    "entities": BACKUP_1019 / "adapters/entity_short_complete_lr1e4_r16_e2",
    "relations": BACKUP_1019 / "adapters/relation_short_canonical_complete_lr1e4_r16_e2",
}
EXPECTED_1019_WEIGHTS = {
    "entities": "b76a39e2773f60c461e0f9803ce1ae086cd96775485ee30fb1b02c9929ea06e4",
    "relations": "52720358d359daccb71861f1bcb42dc0eea02c118c86a066a3e86c7950bc37bc",
}
FROZEN_PLAN = EXP1115 / "long_tail/evaluation/PLAN.json"
FROZEN_CASES = EXP1115 / "long_tail/evaluation/cases.json"
PRIOR_FIXED = EXP1115 / "long_tail/evaluation_fixed_1115/metrics.json"
V2_FINAL = V2_ROOT / "evaluation/final/metrics.json"
EVAL_DIR = V2_ROOT / "evaluation/compare_1019_1026_1115"
MODEL = WORKSPACE / "models/Qwen3-8B"
TRITON_CACHE = WORKSPACE / ".cache/triton"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def infer_shard(shard: int) -> None:
    sys.path.insert(0, str(AGENT))
    from kg_agent.choice_backend import adapter_files_digest, base_input_digest
    from semantic import protocol, runtime

    plan = read_json(FROZEN_PLAN)
    cases = read_json(FROZEN_CASES)
    if sha256_file(FROZEN_CASES) != plan["case_sha256"]:
        raise ValueError("Frozen cases.json hash mismatch")

    # Verify 1019 adapter weights and manifests before patching contract check for cross-schema Schema 1115 inference
    weights = {}
    receipts = {}
    base_digest = base_input_digest(str(MODEL))
    for stage, path in ADAPTERS_1019.items():
        w_sha = sha256_file(path / "adapter_model.safetensors")
        if w_sha != EXPECTED_1019_WEIGHTS[stage]:
            raise ValueError(f"1019 {stage} weight SHA256 mismatch: {w_sha}")
        rec = read_json(path / "training_manifest.json")
        if (
            rec.get("contract") != protocol.CONTRACT
            or rec.get("stage") != stage
            or rec.get("completed") is not True
            or rec.get("smoke_only") is not False
            or rec.get("base_input_sha256") != base_digest
            or rec.get("adapter_files_sha256") != adapter_files_digest(path)
        ):
            raise ValueError(f"1019 {stage} native receipt check failed")
        weights[stage] = w_sha
        receipts[stage] = rec

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"predictions_1019_gpu{shard}.jsonl"
    batches = plan["batches"][shard::2]
    previous = read_predictions(out_path)
    finished = {(r["id"], r["mode"]) for r in previous}

    def verified_1019_receipt(path, stage, *, base_model):
        if Path(path).resolve() != ADAPTERS_1019[stage].resolve() or Path(base_model).resolve() != MODEL.resolve():
            raise ValueError("Unexpected adapter or base model during 1019 cross-schema evaluation")
        return receipts[stage]

    with patch.object(runtime, "check_adapter_contract", verified_1019_receipt):
        gen = runtime.SemanticGenerator(
            str(MODEL),
            str(ADAPTERS_1019["entities"]),
            str(ADAPTERS_1019["relations"]),
            max_input_tokens=plan["max_input"],
            max_new_tokens=plan["max_output"],
            batch_size=plan["batch"],
        )

    import torch
    write_json(EVAL_DIR / f"provenance_1019_gpu{shard}.json", {
        "model": "1019",
        "inference_schema": "1115",
        "ontology_sha256": sha256_file(AGENT / "kg_agent/ontology.json"),
        "protocol_sha256": sha256_file(AGENT / "semantic/protocol.py"),
        "adapters": {k: str(v) for k, v in ADAPTERS_1019.items()},
        "weights": weights,
        "loaded_lora": gen.weight_verification,
        "case_sha256": plan["case_sha256"],
        "entity_variant": "short_source",
        "relation_variant": "short_canonical",
        "short_chars": 2400,
        "overlap": 400,
        "quantization_bit": 0,
        "gpu": torch.cuda.get_device_name(),
        "physical_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })

    with out_path.open("a", encoding="utf-8", buffering=1) as stream:
        for idx, batch in enumerate(batches, 1):
            modes = ("live", "oracle") if cases[batch[0]]["cohort"] == "focus1115" else ("live",)
            for mode in modes:
                if all((k, mode) in finished for k in batch):
                    continue
                docs = [{f: cases[k][f] for f in ("id", "text", "metadata")} for k in batch]
                if mode == "oracle":
                    for doc in docs:
                        doc["oracle_entities"] = [
                            {"id": protocol.entity_id(label, name), "label": label, "name": name, "grounding_verified": True}
                            for label, name, *_ in cases[doc["id"]]["entities"]
                        ]
                t0 = time.monotonic()
                preds = runtime.run_documents(
                    docs, gen,
                    variant="short_canonical",
                    entity_variant="short_source",
                    short_chars=2400,
                    overlap=400,
                    mode=mode,
                    deadline=None,
                )
                for item in preds:
                    key = (item["id"], mode)
                    if key not in finished:
                        rec = {"id": item["id"], "mode": mode, "weights": weights, "case_sha256": plan["case_sha256"], "prediction": item}
                        stream.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                        finished.add(key)
                stream.flush()
                os.fsync(stream.fileno())
                print(f"[1019@schema1115] GPU{shard} batch {idx}/{len(batches)} {mode} {time.monotonic()-t0:.1f}s", flush=True)


def score_and_report() -> dict:
    sys.path.insert(0, str(AGENT))
    sys.path.insert(0, str(OLD_SCRIPTS))
    import evaluate_long_tail as scoring

    plan = read_json(FROZEN_PLAN)
    cases = read_json(FROZEN_CASES)
    preds = {}
    for shard in (0, 1):
        for row in read_predictions(EVAL_DIR / f"predictions_1019_gpu{shard}.jsonl"):
            preds[(row["id"], row["mode"])] = row["prediction"]

    expected = {(k, "live") for k in cases} | {(k, "oracle") for k, v in cases.items() if v["cohort"] == "focus1115"}
    if preds.keys() != expected:
        raise ValueError(f"Incomplete 1019 predictions: got {len(preds)} vs {len(expected)}")

    labels = set(scoring.ONTOLOGY["node_labels"])
    allowed = scoring.SIGNATURES.__contains__
    res, by_case = {}, {}
    parse_subreasons = Counter()
    legacy_entity_types = Counter()
    legacy_relation_labels = Counter()

    for cohort in ("development", "manual20"):
        full, common, fails = [], [], Counter()
        by_origin = {"who_icd11": [], "research_article": []}
        for key, case in cases.items():
            if case["cohort"] != cohort:
                continue
            pred = preds[(key, "live")]
            e_ok, r_ok = scoring.completion(pred)
            atoms = scoring.graph_atoms(case["gold"]) if cohort == "development" else scoring.manual_atoms(case)
            gold_e, gold_r = scoring.scope_atoms(atoms, labels, allowed)
            pred_e, pred_r = scoring.scope_atoms(scoring.graph_atoms(pred["filtered_graph"]), labels, allowed)
            row_score = {
                "id": key,
                "origin": case["source_type"],
                "entity_complete": e_ok,
                "relation_complete": r_ok,
                "entity": scoring.tally(gold_e, pred_e if e_ok else set()),
                "relation": scoring.tally(gold_r, pred_r if r_ok else set()),
            }
            full.append(row_score)
            if case["source_type"] in by_origin:
                by_origin[case["source_type"]].append(row_score)
            common.append(scoring.evaluate_case(case, pred, "filtered_graph"))
            for g in pred["generations"]:
                if g["status"] == "failed":
                    fails[f"{g['stage']}:{g['error']}"] += 1
                    for err in (g.get("parse") or {}).get("errors", []):
                        rsn = err.get("reason", "unknown")
                        parse_subreasons[f"{g['stage']}:{rsn}"] += 1
                        if rsn == "unknown_entity_type":
                            legacy_entity_types[err.get("value", "")] += 1
                        elif rsn == "unknown_or_wrong_source_relation":
                            rec = err.get("record", {})
                            legacy_relation_labels[f"{rec.get('source_type')}->{rec.get('relation_label')}->{rec.get('target_type')}"] += 1
        res[cohort] = {
            "schema1115": scoring.aggregate(full),
            "shared_reference": scoring.aggregate(common),
            "failed_generations": dict(fails),
            "by_origin": {o: scoring.aggregate(rs) for o, rs in by_origin.items() if rs},
        }
        by_case[cohort] = {"schema1115": full, "shared_reference": common}

    focus = {
        mode: [scoring.focus_case(case, preds[(k, mode)]) for k, case in cases.items() if case["cohort"] == "focus1115"]
        for mode in ("live", "oracle")
    }
    res["focus1115"] = {mode: scoring.aggregate(items) for mode, items in focus.items()}
    by_case["focus1115"] = focus

    diagnostics = {
        "parse_error_subreasons": dict(parse_subreasons),
        "top_unknown_entity_types": legacy_entity_types.most_common(15),
        "top_wrong_or_legacy_relations": legacy_relation_labels.most_common(15),
    }

    result = {
        "status": "complete",
        "model": "1019",
        "inference_schema": "1115",
        "cases": len(cases),
        "metrics": res,
        "diagnostics": diagnostics,
        "case_sha256": plan["case_sha256"],
    }
    write_json(EVAL_DIR / "metrics_1019.json", result)
    write_json(EVAL_DIR / "case_scores_1019.json", by_case)
    write_comparison_report(res, diagnostics)
    return result


def write_comparison_report(res_1019: dict, diag_1019: dict) -> None:
    prior = read_json(PRIOR_FIXED)["models"]
    v2_final = read_json(V2_FINAL)["metrics"]

    # Also compute WHO vs research_article split for 1026 and 1115 v1 from evaluation_fixed_1115/case_scores.json
    cases = read_json(FROZEN_CASES)
    prior_cs = read_json(EXP1115 / "long_tail/evaluation_fixed_1115/case_scores.json")
    prior_origin = {}
    for ver in ("1026", "1115"):
        prior_origin[ver] = {}
        for orig in ("who_icd11", "research_article"):
            rows = [r for r in prior_cs[ver]["development"]["schema1115"] if cases[r["id"]]["source_type"] == orig]
            def _agg(st):
                tp = sum(x[st]["tp"] for x in rows)
                fp = sum(x[st]["fp"] for x in rows)
                fn = sum(x[st]["fn"] for x in rows)
                return {
                    "precision": tp / (tp + fp) if tp + fp else 0,
                    "recall": tp / (tp + fn) if tp + fn else 0,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                }
            prior_origin[ver][orig] = {
                "n": len(rows),
                "entity": _agg("entity"),
                "relation": _agg("relation"),
                "entity_complete": sum(x["entity_complete"] for x in rows),
                "relation_complete": sum(x["relation_complete"] for x in rows),
            }

    all_models = [
        ("1019 (旧归档 BF16 2400窗)", res_1019),
        ("1026 (4-bit 全文)", prior["1026"]),
        ("1115 v1 (4-bit 长尾全文)", prior["1115"]),
        ("1115 v2_fixed (BF16 修复3200窗)", v2_final),
    ]

    lines = [
        "# 最新 Schema 1115 统一口径对比：1019 vs 1026 vs 1115 v1 vs 1115 v2_fixed",
        "",
        "四组模型均使用 **Qwen3-8B 底座**、**同一套最新 Schema 1115 提示词/词表/解析器/严格评分口径**，在完全相同的冻结 96 条评测集（64 开发 + 20 人工 + 12 长尾探针）上对比。`1019` 沿用其原生训练窗口视图（`short_source` / `short_canonical` 2400/400、BF16）。",
        "",
        "## 一、总体主表（固定 Schema 1115）",
        "",
        "| 评测集 | 模型 | 实体 P | 实体 R | 实体 F1 | 关系 P | 关系 R | 关系 F1 | 两阶段完成 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort, label in (("development", "64 条开发样本"), ("manual20", "20 篇人工论文")):
        for name, data in all_models:
            v = data[cohort]["schema1115"]
            e, r = v["entity"], v["relation"]
            lines.append(f"| {label} | {name} | {e['precision']:.2%} | {e['recall']:.2%} | {e['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {v['relation_complete']}/{v['n']} |")

    lines.extend([
        "",
        "## 二、64 条开发样本分来源（WHO ICD-11 32 条 vs 论文 32 篇）",
        "",
        "| 来源 | 模型 | 实体 F1 | 关系 P | 关系 R | 关系 F1 | 两阶段完成 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for orig, olabel in (("who_icd11", "WHO ICD-11 (32)"), ("research_article", "研究论文 (32)")):
        for name, src in (
            ("1019 (旧归档 BF16 2400窗)", res_1019["development"]["by_origin"][orig]),
            ("1026 (4-bit 全文)", prior_origin["1026"][orig]),
            ("1115 v1 (4-bit 长尾全文)", prior_origin["1115"][orig]),
            ("1115 v2_fixed (BF16 修复3200窗)", v2_final["development"]["by_origin"][orig]),
        ):
            e, r = src["entity"], src["relation"]
            lines.append(f"| {olabel} | {name} | {e['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {src['relation_complete']}/{src['n']} |")

    lines.extend([
        "",
        "## 三、12 条 1115 长尾探针",
        "",
        "| 模型 | 端到端实体 F1 | 端到端关系命中 (F1) | 参考实体关系命中 (F1) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, data in all_models:
        fl, fo = data["focus1115"]["live"], data["focus1115"]["oracle"]
        lines.append(
            f"| {name} | {fl['entity']['f1']:.2%} | "
            f"{fl['relation']['tp']}/{fl['relation']['tp']+fl['relation']['fn']} ({fl['relation']['f1']:.2%}) | "
            f"{fo['relation']['tp']}/{fo['relation']['tp']+fo['relation']['fn']} ({fo['relation']['f1']:.2%}) |"
        )

    lines.extend([
        "",
        "## 四、1019 在 Schema 1115 下的失败与旧词表漂移诊断",
        "",
        f"- 64 条开发集失败窗口：`{json.dumps(res_1019['development']['failed_generations'], ensure_ascii=False)}`",
        f"- 20 篇人工集失败窗口：`{json.dumps(res_1019['manual20']['failed_generations'], ensure_ascii=False)}`",
        f"- 解析子错误分布：`{json.dumps(diag_1019['parse_error_subreasons'], ensure_ascii=False)}`",
        f"- Top 未知/旧版实体类型：`{json.dumps(diag_1019['top_unknown_entity_types'], ensure_ascii=False)}`",
        f"- Top 非 1115 / 旧版关系签名：`{json.dumps(diag_1019['top_wrong_or_legacy_relations'], ensure_ascii=False)}`",
        "",
    ])
    (EVAL_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_all() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    TRITON_CACHE.mkdir(parents=True, exist_ok=True)

    def run_gpu(shard: int):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(shard),
            TRITON_CACHE_DIR=str(TRITON_CACHE),
            PYTORCH_ALLOC_CONF="expandable_segments:True",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
            PYTHONUNBUFFERED="1",
        )
        with (EVAL_DIR / f"gpu{shard}.log").open("a", encoding="utf-8") as log:
            subprocess.run([sys.executable, __file__, "--shard", str(shard)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_gpu, s) for s in (0, 1)]
        for f in futs:
            f.result()
    score_and_report()
    print((EVAL_DIR / "REPORT.md").read_text(encoding="utf-8"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        score_and_report()
    elif args.shard is not None:
        infer_shard(args.shard)
    else:
        run_all()


if __name__ == "__main__":
    main()
