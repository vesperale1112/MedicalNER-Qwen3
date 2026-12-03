"""Evaluate Qwen3.5-9B v2_qwen35 checkpoints on the exact frozen 96-case Schema 1115 suite."""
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

V2_Q35 = Path(__file__).resolve().parents[1]
EXP1115 = V2_Q35.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_Q35 / "implementation/agent"
if not AGENT.exists():
    AGENT = EXP1115.parents[1] / "agent"
OLD_SCRIPTS = EXP1115 / "scripts"
OUT_MODELS = WORKSPACE / "outputs/robo_lakeside_schema1115_two_stage_v2_qwen35"
FROZEN_PLAN = EXP1115 / "long_tail/evaluation/PLAN.json"
FROZEN_CASES = EXP1115 / "long_tail/evaluation/cases.json"
PRIOR_FIXED = EXP1115 / "long_tail/evaluation_fixed_1115/metrics.json"
V2_Q3_FINAL = EXP1115 / "v2_fixed/evaluation/final/metrics.json"
MODEL = WORKSPACE / "models/Qwen3.5-9B"
VENV_PYTHON = WORKSPACE / ".venv_qwen35/bin/python"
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


def resolve_adapters(tag: str) -> dict[str, Path]:
    if tag == "final":
        return {"entities": OUT_MODELS / "entities", "relations": OUT_MODELS / "relations"}
    if tag == "ep1":
        res = {}
        for st in ("entities", "relations"):
            ckpts = sorted((OUT_MODELS / st).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
            if not ckpts:
                raise ValueError(f"No checkpoints found for {st}")
            res[st] = ckpts[0]
        return res
    raise ValueError(f"Unknown checkpoint tag: {tag}")


def infer_shard(tag: str, shard: int):
    sys.path.insert(0, str(AGENT))
    from semantic import protocol
    from semantic.runtime import SemanticGenerator, run_documents

    data_manifest = read_json(EXP1115 / "v2_fixed/data/STAGE_RELEASE.json")
    short_chars = data_manifest["window_short_chars"]
    overlap = data_manifest["window_overlap"]

    plan = read_json(FROZEN_PLAN)
    cases = read_json(FROZEN_CASES)
    if sha256_file(FROZEN_CASES) != plan["case_sha256"]:
        raise ValueError("Frozen cases.json hash mismatch")

    adapters = resolve_adapters(tag)
    weights = {st: sha256_file(adapters[st] / "adapter_model.safetensors") for st in ("entities", "relations")}
    eval_dir = V2_Q35 / "evaluation" / tag
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / f"predictions_gpu{shard}.jsonl"

    batches = plan["batches"][shard::2]
    previous = read_predictions(out_path)
    finished = {(r["id"], r["mode"]) for r in previous}

    gen = SemanticGenerator(
        str(MODEL),
        str(adapters["entities"]),
        str(adapters["relations"]),
        max_input_tokens=plan["max_input"],
        max_new_tokens=plan["max_output"],
        batch_size=plan["batch"],
    )
    import torch
    write_json(eval_dir / f"provenance_gpu{shard}.json", {
        "tag": tag,
        "base_model": str(MODEL),
        "adapters": {k: str(v) for k, v in adapters.items()},
        "weights": weights,
        "loaded_lora": gen.weight_verification,
        "case_sha256": plan["case_sha256"],
        "window_short_chars": short_chars,
        "window_overlap": overlap,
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
                preds = run_documents(
                    docs, gen,
                    variant="short_canonical",
                    entity_variant="short_source",
                    short_chars=short_chars,
                    overlap=overlap,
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
                print(f"[qwen35:{tag}] GPU{shard} batch {idx}/{len(batches)} {mode} {time.monotonic()-t0:.1f}s", flush=True)


def score_tag(tag: str) -> dict:
    sys.path.insert(0, str(AGENT))
    sys.path.insert(0, str(OLD_SCRIPTS))
    import evaluate_long_tail as scoring

    plan = read_json(FROZEN_PLAN)
    cases = read_json(FROZEN_CASES)
    eval_dir = V2_Q35 / "evaluation" / tag
    preds = {}
    for shard in (0, 1):
        for row in read_predictions(eval_dir / f"predictions_gpu{shard}.jsonl"):
            preds[(row["id"], row["mode"])] = row["prediction"]

    expected = {(k, "live") for k in cases} | {(k, "oracle") for k, v in cases.items() if v["cohort"] == "focus1115"}
    if preds.keys() != expected:
        raise ValueError(f"Incomplete predictions for {tag}: got {len(preds)} vs {len(expected)}")

    labels = set(scoring.ONTOLOGY["node_labels"])
    allowed = scoring.SIGNATURES.__contains__
    res, by_case = {}, {}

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
            fails.update(f"{g['stage']}:{g['error']}" for g in pred["generations"] if g["status"] == "failed")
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

    result = {"status": "complete", "base_model": str(MODEL), "tag": tag, "cases": len(cases), "metrics": res, "case_sha256": plan["case_sha256"]}
    write_json(eval_dir / "metrics.json", result)
    write_json(eval_dir / "case_scores.json", by_case)
    write_report(eval_dir, tag, res)
    return result


def write_report(eval_dir: Path, tag: str, res: dict) -> None:
    prior = read_json(PRIOR_FIXED)["models"] if PRIOR_FIXED.exists() else {}
    q3_v2 = read_json(V2_Q3_FINAL)["metrics"] if V2_Q3_FINAL.exists() else {}
    lines = [
        f"# Schema 1115 代际对比评测报告：Qwen3.5-9B ({tag}) vs Qwen3-8B",
        "",
        "使用完全相同的 `v2_fixed` 训练集与 96 条冻结评测集（固定 1115 Schema 严格评分口径）。",
        "",
        "| 评测集 | 模型 | 实体 P | 实体 R | 实体 F1 | 关系 P | 关系 R | 关系 F1 | 两阶段完成 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort, label in (("development", "64 条开发样本"), ("manual20", "20 篇人工标注论文")):
        for old_ver in ("1026", "1115"):
            if old_ver in prior:
                v = prior[old_ver][cohort]["schema1115"]
                e, r = v["entity"], v["relation"]
                lines.append(f"| {label} | Qwen3-8B `{old_ver}` (历史) | {e['precision']:.2%} | {e['recall']:.2%} | {e['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {v['relation_complete']}/{v['n']} |")
        if cohort in q3_v2:
            v = q3_v2[cohort]["schema1115"]
            e, r = v["entity"], v["relation"]
            lines.append(f"| {label} | Qwen3-8B `v2_fixed` (ep2) | {e['precision']:.2%} | {e['recall']:.2%} | {e['f1']:.2%} | {r['precision']:.2%} | {r['recall']:.2%} | {r['f1']:.2%} | {v['relation_complete']}/{v['n']} |")
        v = res[cohort]["schema1115"]
        e, r = v["entity"], v["relation"]
        lines.append(f"| {label} | **Qwen3.5-9B `v2_qwen35` ({tag})** | **{e['precision']:.2%}** | **{e['recall']:.2%}** | **{e['f1']:.2%}** | **{r['precision']:.2%}** | **{r['recall']:.2%}** | **{r['f1']:.2%}** | **{v['relation_complete']}/{v['n']}** |")

    lines.extend([
        "",
        "## 12 条 1115 长尾探针",
        "",
        "| 模型 | 端到端实体 F1 | 端到端关系命中 (F1) | 参考实体关系命中 (F1) |",
        "| --- | ---: | ---: | ---: |",
    ])
    if "focus1115" in q3_v2:
        fl, fo = q3_v2["focus1115"]["live"], q3_v2["focus1115"]["oracle"]
        lines.append(f"| Qwen3-8B `v2_fixed` (ep2) | {fl['entity']['f1']:.2%} | {fl['relation']['tp']}/{fl['relation']['tp']+fl['relation']['fn']} ({fl['relation']['f1']:.2%}) | {fo['relation']['tp']}/{fo['relation']['tp']+fo['relation']['fn']} ({fo['relation']['f1']:.2%}) |")
    fl, fo = res["focus1115"]["live"], res["focus1115"]["oracle"]
    lines.append(f"| **Qwen3.5-9B `v2_qwen35` ({tag})** | **{fl['entity']['f1']:.2%}** | **{fl['relation']['tp']}/{fl['relation']['tp']+fl['relation']['fn']} ({fl['relation']['f1']:.2%})** | **{fo['relation']['tp']}/{fo['relation']['tp']+fo['relation']['fn']} ({fo['relation']['f1']:.2%})** |")

    lines.extend([
        "",
        "## 分来源与失败窗口诊断",
        "",
        f"- 64 条开发集分来源：`{json.dumps(res['development']['by_origin'], ensure_ascii=False)}`",
        f"- 64 条开发集失败窗口：`{json.dumps(res['development']['failed_generations'], ensure_ascii=False)}`",
        f"- 20 篇人工集失败窗口：`{json.dumps(res['manual20']['failed_generations'], ensure_ascii=False)}`",
        "",
    ])
    (eval_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_all(tag: str):
    eval_dir = V2_Q35 / "evaluation" / tag
    eval_dir.mkdir(parents=True, exist_ok=True)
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
        with (eval_dir / f"gpu{shard}.log").open("a", encoding="utf-8") as log:
            subprocess.run([str(VENV_PYTHON), __file__, "--tag", tag, "--shard", str(shard)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(run_gpu, s) for s in (0, 1)]
        for f in futs:
            f.result()
    result = score_tag(tag)
    print(f"Qwen3.5-9B Evaluation [{tag}] COMPLETE: {eval_dir / 'REPORT.md'}", flush=True)
    print((eval_dir / "REPORT.md").read_text(encoding="utf-8"), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=("ep1", "final"), default="final")
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        score_tag(args.tag)
    elif args.shard is not None:
        infer_shard(args.tag, args.shard)
    else:
        run_all(args.tag)


if __name__ == "__main__":
    main()
