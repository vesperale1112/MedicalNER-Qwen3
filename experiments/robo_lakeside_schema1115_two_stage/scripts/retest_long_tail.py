"""Run both adapters on the frozen evaluation cases with per-sequence token budgets."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


RELEASE = Path(__file__).resolve().parents[1]
PREVIOUS = RELEASE.parent / "robo_lakeside_schema1026_two_stage_20261109"
ORIGINAL = RELEASE / "long_tail/evaluation"
OUTPUT = RELEASE / "long_tail/evaluation_retest"
MODEL = RELEASE.parents[2] / "models/Qwen3-8B"
VERSIONS = {"1026": PREVIOUS, "1115": RELEASE}
GPU_ORDER = (("1026", "1115"), ("1115", "1026"))
STAGES = ("entities", "relations")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def load_cases(plan):
    path = ORIGINAL / "cases.json"
    if digest(path) != plan["case_sha256"]:
        raise ValueError("Frozen reference cases changed")
    return read(path)


def make_plan():
    from evaluate_long_tail import load_plan, receipt_inputs

    original, cases = load_plan()
    old = read(PREVIOUS / "TRAINING_RESULTS.json")
    new = receipt_inputs(original)
    models = {}
    for version, receipts in (("1026", old), ("1115", new)):
        models[version] = {}
        for stage in STAGES:
            item = receipts[stage]
            path = Path(item["adapter" if version == "1026" else "output"])
            if digest(path / "adapter_model.safetensors") != item["weights_sha256"]:
                raise ValueError(f"{version} {stage} saved weights changed")
            models[version][stage] = dict(path=str(path), sha256=item["weights_sha256"])
    runtime_hash = {digest(root / "implementation/agent/semantic/runtime.py") for root in VERSIONS.values()}
    if len(runtime_hash) != 1:
        raise ValueError("The two runs use different inference runtimes")
    if Counter(case["cohort"] for case in cases.values()) != {"development": 64, "manual20": 20, "focus1115": 12}:
        raise ValueError("Unexpected frozen case population")
    return dict(case_sha256=original["case_sha256"], original_plan_sha256=digest(ORIGINAL / "PLAN.json"),
                runtime_sha256=runtime_hash.pop(), batches=original["batches"], models=models,
                batch_size=original["batch"], max_input=original["max_input"], max_output=original["max_output"],
                deadline_seconds=None, gpu_order=GPU_ORDER, decoding="greedy",
                score="original exact scorer with both graph views and fresh predictions for both model versions")


def read_predictions(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def assigned_batches(plan, cases, version, shard):
    return [batch for batch in plan["batches"][shard::2]
            if version == "1115" or plan.get("fixed_inference_schema") is not None
            or cases[batch[0]]["cohort"] != "focus1115"]


def modes(cases, batch):
    return ("live", "oracle") if cases[batch[0]]["cohort"] == "focus1115" else ("live",)


def infer(version, shard, *, output=OUTPUT, implementation=None, generator_factory=None):
    agent = (implementation or VERSIONS[version]) / "implementation/agent"
    sys.path.insert(0, str(agent))
    from semantic import protocol
    from semantic.runtime import SemanticGenerator, run_documents

    plan = read(output / "PLAN.json")
    cases = load_cases(plan)
    models = plan["models"][version]
    hashes = {stage: model["sha256"] for stage, model in models.items()}
    for stage, model in models.items():
        if digest(Path(model["path"]) / "adapter_model.safetensors") != hashes[stage]:
            raise ValueError(f"{version} {stage} weight hash changed before inference")
    if digest(agent / "semantic/runtime.py") != plan["runtime_sha256"]:
        raise ValueError("The inference runtime changed after freezing the plan")
    batches = assigned_batches(plan, cases, version, shard)
    expected = {(key, mode) for batch in batches for mode in modes(cases, batch) for key in batch}
    path = output / f"predictions_{version}_gpu{shard}.jsonl"
    previous = read_predictions(path)
    finished = {(row["id"], row["mode"]) for row in previous}
    if (len(finished) != len(previous) or not finished <= expected
            or any(row["weights"] != hashes or row["case_sha256"] != plan["case_sha256"] for row in previous)):
        raise ValueError("Existing predictions have a different identity, source, or weight hash")
    if finished == expected:
        return
    make_generator = generator_factory or SemanticGenerator
    generator = make_generator(str(MODEL), models["entities"]["path"], models["relations"]["path"],
                               max_input_tokens=plan["max_input"], max_new_tokens=plan["max_output"], batch_size=plan["batch_size"])
    import torch

    save(output / f"provenance_{version}_gpu{shard}.json",
         dict(weights=hashes, loaded_lora=generator.weight_verification, runtime_sha256=plan["runtime_sha256"],
              case_sha256=plan["case_sha256"], gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
              physical_device=os.environ.get("CUDA_VISIBLE_DEVICES"), deadline_seconds=None,
              ontology_sha256=digest(agent / "kg_agent/ontology.json"), protocol_sha256=digest(agent / "semantic/protocol.py")))
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for idx, batch in enumerate(batches, 1):
            for mode in modes(cases, batch):
                if all((key, mode) in finished for key in batch):
                    continue
                docs = [{name: cases[key][name] for name in ("id", "text", "metadata")} for key in batch]
                if mode == "oracle":
                    for document in docs:
                        document["oracle_entities"] = [
                            dict(id=protocol.entity_id(label, name), label=label, name=name, grounding_verified=True)
                            for label, name, *_ in cases[document["id"]]["entities"]]
                start = time.monotonic()
                predictions = run_documents(docs, generator, variant="full_source", entity_variant="full_source", mode=mode, deadline=None)
                if [item["id"] for item in predictions] != batch:
                    raise ValueError("Unexpected prediction case IDs")
                for item in predictions:
                    key = item["id"], mode
                    if key not in finished:
                        record = dict(id=item["id"], mode=mode, weights=hashes, case_sha256=plan["case_sha256"], prediction=item)
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        finished.add(key)
                stream.flush()
                os.fsync(stream.fileno())
                print(f"{version} GPU{shard} batch {idx}/{len(batches)} {mode} {time.monotonic()-start:.1f}s", flush=True)
    if finished != expected:
        raise ValueError("Prediction population is incomplete")


def score():
    from evaluate_long_tail import aggregate, evaluate_case, focus_case

    plan = read(OUTPUT / "PLAN.json")
    cases = load_cases(plan)
    models, scores = {}, {}
    for version in VERSIONS:
        predictions = {}
        for shard in range(2):
            hashes = {stage: item["sha256"] for stage, item in plan["models"][version].items()}
            records = read_predictions(OUTPUT / f"predictions_{version}_gpu{shard}.jsonl")
            expected = {(key, mode) for batch in assigned_batches(plan, cases, version, shard)
                        for mode in modes(cases, batch) for key in batch}
            observed = {(row["id"], row["mode"]) for row in records}
            if len(observed) != len(records) or observed != expected or observed & predictions.keys():
                raise ValueError(f"Missing or duplicate records in {version} GPU {shard}")
            for row in records:
                pred = row["prediction"]
                if (row["weights"] != hashes or row["case_sha256"] != plan["case_sha256"]
                        or pred["id"] != row["id"] or pred["mode"] != row["mode"]
                        or pred["trace"].get("deadline_exhausted")):
                    raise ValueError("Prediction proof does not match the frozen evaluation protocol")
                predictions[row["id"], row["mode"]] = pred
        models[version], scores[version] = {}, {}
        for cohort in ("development", "manual20"):
            ids = [key for key, item in cases.items() if item["cohort"] == cohort]
            metrics, details = {}, {}
            for view in ("raw_graph", "filtered_graph"):
                rows = [evaluate_case(cases[key], predictions[key, "live"], view) for key in ids]
                details[view], metrics[view] = rows, aggregate(rows)
            metrics["failed_generations"] = {stage: dict(Counter(run["error"] for key in ids
                          for run in predictions[key, "live"]["generations"] if run["stage"] == stage and run["status"] == "failed"))
                          for stage in STAGES}
            models[version][cohort], scores[version][cohort] = metrics, details
        if version == "1115":
            focus = {mode: [focus_case(item, predictions[key, mode]) for key, item in cases.items() if item["cohort"] == "focus1115"]
                     for mode in ("live", "oracle")}
            scores[version]["focus1115"] = focus
            models[version]["focus1115"] = {mode: aggregate(rows) for mode, rows in focus.items()}
    result = dict(status="complete", models=models, case_sha256=plan["case_sha256"],
                  evaluation_plan_sha256=digest(OUTPUT / "PLAN.json"))
    save(OUTPUT / "metrics.json", result)
    save(OUTPUT / "case_scores.json", scores)
    write_report(result)
    return result


def write_report(result):
    lines = ["# 1026 与 1115 同批复测", "", "两版均使用正式权重重新推理。64 条开发集与 20 篇人工标注论文沿用原冻结输入、原批次和原精确评分规则。",
             "每个配对样本在同一张 4090 上测试两版。每阶段输入上限为 8,192 token，输出上限为 4,096 token，取消共享批次倒计时。",
             "", "| 集合 | 版本 | 原始实体 F1 | 原始关系 F1 | 过滤后实体 F1 | 过滤后关系 F1 | 两阶段完成 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for cohort, label in (("development", "冻结开发集"), ("manual20", "人工标注集")):
        for version, model in result["models"].items():
            vals = model[cohort]
            percentages = [f"{vals[view][stage]['f1']:.2%}" for view in ("raw_graph", "filtered_graph") for stage in ("entity", "relation")]
            row = [label, version, *percentages, f"{vals['raw_graph']['relation_complete']}/{vals['raw_graph']['n']}"]
            lines.append("| " + " | ".join(row) + " |")
    focus = result["models"]["1115"]["focus1115"]
    live, oracle = focus["live"]["relation"], focus["oracle"]["relation"]
    lines.extend(["", f"12 条 1115 长尾探针中，端到端命中 {live['tp']}/{live['tp']+live['fn']} 条关系，提供正确实体后命中 {oracle['tp']}/{oracle['tp']+oracle['fn']} 条。",
                  "原始评分把失败输出的非空行计作额外误检。过滤后评分保留失败样本的漏检分母，并计入通过协议和原文校验的输出。",
                  "", "[复测指标](metrics.json) · [逐例评分](case_scores.json) · [复测计划](PLAN.json)", ""])
    (OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def launch():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = json.loads(json.dumps(make_plan()))
        plan_path = OUTPUT / "PLAN.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError("Retest directory has a different frozen plan")
        if not plan_path.exists():
            save(plan_path, plan)
        save(OUTPUT / "STATUS.json", {"status": "running"})

        def run_gpu(shard):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
            for version in GPU_ORDER[shard]:
                log = OUTPUT / f"{version}_gpu{shard}.log"
                print(f"Starting {version} on GPU {shard}", flush=True)
                with log.open("a", encoding="utf-8") as stream:
                    subprocess.run([sys.executable, __file__, "--worker", version, "--shard", str(shard)],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                print(f"Finished {version} on GPU {shard}", flush=True)

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(run_gpu, shard) for shard in range(2)]
                for job in jobs:
                    job.result()
            score()
        except Exception as exc:
            save(OUTPUT / "STATUS.json", {"status": "failed", "error": str(exc)})
            raise
        save(OUTPUT / "STATUS.json", {"status": "complete"})
        print(f"Retest complete: {OUTPUT / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=tuple(VERSIONS))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.worker is None:
        launch()
    elif args.shard is None:
        parser.error("--worker requires --shard")
    else:
        infer(args.worker, args.shard)
