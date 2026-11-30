"""Compare the two adapter releases with schema1115 held fixed at inference."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import retest_long_tail as runner


OUTPUT = runner.RELEASE / "long_tail/evaluation_fixed_1115"
AGENT = runner.RELEASE / "implementation/agent"
NATIVE = runner.PREVIOUS / "implementation/agent"
VERSIONS = ("1026", "1115")


def native_check():
    sys.path.insert(0, str(NATIVE))
    from semantic.runtime import check_adapter_contract

    models = runner.read(runner.OUTPUT / "PLAN.json")["models"]["1026"]
    checks = {}
    for stage, item in models.items():
        path = Path(item["path"])
        receipt = check_adapter_contract(path, stage, base_model=str(runner.MODEL))
        checks[stage] = dict(path=str(path), weights=item["sha256"], receipt_sha256=runner.digest(path / "training_manifest.json"),
                             native_ontology=receipt["ontology_sha256"], native_protocol=receipt["protocol_sha256"])
    print(json.dumps(checks))


def record_path(version, shard):
    directory = runner.OUTPUT if version == "1115" else OUTPUT
    return directory / f"predictions_{version}_gpu{shard}.jsonl"


def check_records(plan, cases, version, shard):
    from evaluate_long_tail import protocol

    path = record_path(version, shard)
    records = runner.read_predictions(path)
    expected = {(case, mode) for batch in runner.assigned_batches(plan, cases, version, shard)
                for mode in runner.modes(cases, batch) for case in batch}
    observed = {(row["id"], row["mode"]) for row in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError(f"Wrong evaluated population for {version} GPU {shard}")
    artifact = path.parent / f"provenance_{version}_gpu{shard}.json"
    provenance = runner.read(artifact)
    expected_weights = {stage: info["sha256"] for stage, info in plan["models"][version].items()}
    if (provenance["case_sha256"] != plan["case_sha256"] or provenance["runtime_sha256"] != plan["runtime_sha256"]
            or provenance["physical_device"] != str(shard) or provenance["deadline_seconds"] is not None
            or provenance["weights"] != expected_weights or provenance["torch_version"] != plan["torch_version"]):
        raise ValueError(f"Runtime provenance mismatch for {version} GPU {shard}")
    if set(provenance["loaded_lora"]) != set(expected_weights):
        raise ValueError("Missing GPU weight verification")
    for item in provenance["loaded_lora"].values():
        if item["expected_sha256"] != item["cuda_sha256"]:
            raise ValueError("Unexpected GPU adapter fingerprint")
    if version == "1026" and (provenance["ontology_sha256"] != plan["fixed_ontology_sha256"]
                              or provenance["protocol_sha256"] != plan["fixed_protocol_sha256"]):
        raise ValueError("1026 adapter was not loaded under the 1115 inference protocol")
    for row in records:
        pred = row["prediction"]
        if (row["weights"] != expected_weights or row["case_sha256"] != plan["case_sha256"]
                or pred["id"] != row["id"] or pred["mode"] != row["mode"] or pred["trace"].get("deadline_exhausted")):
            raise ValueError("Prediction identity or budget differs from the frozen plan")
        for gen in pred["generations"]:
            if gen["stage"] == "entities":
                prompt = protocol.build_entity_prompt(gen["text"], gen["metadata"], "source")
            else:
                prompt = protocol.build_relation_prompt(gen["text"], gen["entities"], gen["metadata"], "source")
            if gen["prompt"] != prompt or gen["text"] != cases[row["id"]]["text"]:
                raise ValueError(f"Stored inference differs from its 1115 prompt or input text: {row['id']}")
            trace = gen["generation_trace"]
            if trace.get("max_new_tokens", plan["max_output"]) != plan["max_output"] or trace.get("generated_tokens", 0) > plan["max_output"]:
                raise ValueError("Stored inference exceeds the frozen token budget")
    return {(row["id"], row["mode"]): row["prediction"] for row in records}


def make_plan():
    import torch

    if runner.read(runner.OUTPUT / "STATUS.json")["status"] != "complete":
        raise ValueError("The 1115 reference run is incomplete")
    prior = runner.read(runner.OUTPUT / "PLAN.json")
    plan = json.loads(json.dumps(runner.make_plan()))
    if prior != plan:
        raise ValueError("The prior 1115 run no longer matches its inputs, weights or token settings")
    plan.update(fixed_inference_schema="1115", fixed_ontology_sha256=runner.digest(AGENT / "kg_agent/ontology.json"),
                fixed_protocol_sha256=runner.digest(AGENT / "semantic/protocol.py"), torch_version=torch.__version__,
                reused_1115_predictions={str(n): runner.digest(record_path("1115", n)) for n in range(2)})
    cases = runner.load_cases(plan)
    for shard in range(2):
        check_records(plan, cases, "1115", shard)
    verified = subprocess.check_output([sys.executable, __file__, "--native-check"], text=True)
    plan["native_1026_verification"] = json.loads(verified)
    return plan


def infer_old(shard):
    plan = runner.read(OUTPUT / "PLAN.json")
    if (runner.digest(AGENT / "kg_agent/ontology.json") != plan["fixed_ontology_sha256"]
            or runner.digest(AGENT / "semantic/protocol.py") != plan["fixed_protocol_sha256"]):
        raise ValueError("The frozen 1115 ontology or protocol changed")

    def create_generator(base_model, entities, relations, **kwargs):
        from semantic import runtime

        verified = plan["native_1026_verification"]
        if Path(runtime.p.__file__).resolve() != AGENT / "semantic/protocol.py":
            raise ValueError("The active prompt and parser are not the 1115 protocol")

        def original_receipt(path, stage, *, base_model):
            info = verified[stage]
            actual_path = Path(path)
            if (actual_path != Path(info["path"]) or Path(base_model) != runner.MODEL
                    or runner.digest(actual_path / "training_manifest.json") != info["receipt_sha256"]
                    or runner.digest(actual_path / "adapter_model.safetensors") != info["weights"]):
                raise ValueError("The cross-schema evaluation adapter differs from the verified 1026 artifact")
            return runner.read(actual_path / "training_manifest.json")

        # Load only these separately verified legacy adapters for this one experiment.
        # The regular constructor guard is restored before any inference starts.
        with patch.object(runtime, "check_adapter_contract", original_receipt):
            return runtime.SemanticGenerator(base_model, entities, relations, **kwargs)

    runner.infer("1026", shard, output=OUTPUT, implementation=runner.RELEASE, generator_factory=create_generator)


def score():
    import evaluate_long_tail as scoring

    plan = runner.read(OUTPUT / "PLAN.json")
    cases = runner.load_cases(plan)
    labels = set(scoring.ONTOLOGY["node_labels"])
    allowed = scoring.SIGNATURES.__contains__
    predictions, results, case_scores, references = {}, {}, {}, {}
    for version in VERSIONS:
        predictions[version] = {}
        for shard in range(2):
            if version == "1115" and runner.digest(record_path(version, shard)) != plan["reused_1115_predictions"][str(shard)]:
                raise ValueError("The paired 1115 predictions changed after verification")
            predictions[version].update(check_records(plan, cases, version, shard))
    for key in predictions["1026"]:
        for mode in ("entities", "relations"):
            # Gold-entity diagnostics and all entity prompts have identical input by construction.
            if mode == "relations" and key[1] == "live":
                continue
            a, b = [[g["prompt"] for g in predictions[version][key]["generations"] if g["stage"] == mode] for version in VERSIONS]
            if a != b:
                raise ValueError(f"The two adapters received different fixed-schema prompts for {key}")
    for version, rows in predictions.items():
        results[version], case_scores[version] = {}, {}
        for cohort in ("development", "manual20"):
            full, common, generations, dropped = [], [], Counter(), Counter()
            for key, case in cases.items():
                if case["cohort"] != cohort:
                    continue
                pred = rows[key, "live"]
                e_complete, r_complete = scoring.completion(pred)
                atoms = scoring.graph_atoms(case["gold"]) if cohort == "development" else scoring.manual_atoms(case)
                gold_e, gold_r = scoring.scope_atoms(atoms, labels, allowed)
                dropped.update(entities=len(atoms[0]) - len(gold_e), relations=len(atoms[1]) - len(gold_r))
                pred_e, pred_r = scoring.scope_atoms(scoring.graph_atoms(pred["filtered_graph"]), labels, allowed)
                full.append(dict(id=key, entity_complete=e_complete, relation_complete=r_complete,
                                 entity=scoring.tally(gold_e, pred_e if e_complete else set()),
                                 relation=scoring.tally(gold_r, pred_r if r_complete else set())))
                common.append(scoring.evaluate_case(case, pred, "filtered_graph"))
                generations.update(f'{run["stage"]}:{run["error"]}' for run in pred["generations"] if run["status"] == "failed")
            results[version][cohort] = {"schema1115": scoring.aggregate(full), "shared_reference": scoring.aggregate(common),
                                       "failed_generations": dict(generations)}
            case_scores[version][cohort] = dict(schema1115=full, shared_reference=common)
            references[cohort] = {"entities_outside_1115": dropped["entities"], "relations_outside_1115": dropped["relations"]}
        focus = {mode: [scoring.focus_case(case, rows[key, mode]) for key, case in cases.items() if case["cohort"] == "focus1115"]
                 for mode in ("live", "oracle")}
        results[version]["focus1115"] = {mode: scoring.aggregate(items) for mode, items in focus.items()}
        case_scores[version]["focus1115"] = focus
    result = dict(status="complete", inference_schema="1115", cases=len(cases), models=results, historical_references=references,
                  plan_sha256=runner.digest(OUTPUT / "PLAN.json"))
    runner.save(OUTPUT / "metrics.json", result)
    runner.save(OUTPUT / "case_scores.json", case_scores)
    write_report(result)


def write_report(result):
    lines = ["# 固定 1115 Schema 的双阶段对比", "", "两版权重使用同一套 1115 提示词、实体类型、关系词表和解析规则。1026 重新推理，1115 的上一轮结果通过了逐条提示词、权重、样本与预算核验。",
             "两版在同一张 4090 上处理每个配对样本。输出上限为每阶段 4,096 token。端到端关系阶段接收各自的实体输出。",
             "", "| 评测集 | 权重 | 实体精确率 | 关系精确率 | 关系 F1 | 两阶段完成 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for key, label in (("development", "64 条开发样本"), ("manual20", "20 篇人工标注论文")):
        for version, model in result["models"].items():
            value = model[key]["schema1115"]
            lines.append(f"| {label} | {version} | {value['entity']['precision']:.2%} | {value['relation']['precision']:.2%} | {value['relation']['f1']:.2%} | {value['relation_complete']}/{value['n']} |")
    manual = result["models"]["1115"]["manual20"]["schema1115"]["relation"]
    usable = manual["tp"] + manual["fn"]
    total = usable + result["historical_references"]["manual20"]["relations_outside_1115"]
    lines.extend(["", f"历史标注按 1115 的关系名称和方向对齐。人工集的 {total} 条参考关系中，{usable} 条符合 1115 允许的签名并计入主表。新增签名在历史参考中的标注覆盖有限。共有范围分数另列在指标文件。",
                  "", "| 12 条长尾诊断 | 端到端关系命中 | 提供参考实体后关系命中 |", "| --- | ---: | ---: |"])
    for version, value in result["models"].items():
        live, oracle = [value["focus1115"][mode]["relation"] for mode in ("live", "oracle")]
        lines.append(f"| {version} | {live['tp']}/{live['tp']+live['fn']} | {oracle['tp']}/{oracle['tp']+oracle['fn']} |")
    lines.extend(["", "[指标](metrics.json) · [逐例评分](case_scores.json) · [冻结计划](PLAN.json)", ""])
    (OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def launch():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = make_plan()
        plan_path = OUTPUT / "PLAN.json"
        if plan_path.exists() and runner.read(plan_path) != plan:
            raise ValueError("Existing fixed-schema evaluation has a different frozen plan")
        if not plan_path.exists():
            runner.save(plan_path, plan)
        runner.save(OUTPUT / "STATUS.json", {"status": "running"})

        def run_gpu(shard):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
            with (OUTPUT / f"gpu{shard}.log").open("a", encoding="utf-8") as log:
                subprocess.run([sys.executable, __file__, "--shard", str(shard)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"1026 on 1115 schema completed GPU {shard}", flush=True)

        try:
            print("Verified the 1115 predictions and the original 1026 receipts", flush=True)
            with ThreadPoolExecutor(max_workers=2) as workers:
                jobs = [workers.submit(run_gpu, shard) for shard in range(2)]
                for job in jobs:
                    job.result()
            score()
        except Exception as exc:
            runner.save(OUTPUT / "STATUS.json", {"status": "failed", "error": str(exc)})
            raise
        runner.save(OUTPUT / "STATUS.json", {"status": "complete"})
        print(f"Fixed 1115 schema evaluation complete: {OUTPUT / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--native-check", action="store_true")
    actions.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.native_check:
        native_check()
    elif args.shard is not None:
        infer_old(args.shard)
    else:
        launch()
