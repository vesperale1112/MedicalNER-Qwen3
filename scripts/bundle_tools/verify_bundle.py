#!/usr/bin/env python3
"""Verify package hashes, schemas and self-contained tests without calling an API."""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/bundle_tools"))


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def smoke_pipeline() -> dict:
    from import_articles import import_inputs
    from finalize_extraction import finalize
    from kg_lora import article_cleaning as cleaning, article_extraction as extraction, article_training as training
    with tempfile.TemporaryDirectory(prefix="medicalner_bundle_smoke_") as folder:
        root = Path(folder)
        originals = root / "originals"
        originals.mkdir()
        records, decisions, graphs = [], [], {}
        for index in range(4):
            text = f"Example symptom {index} is a symptom of Example disease {index}."
            records.append({"index": index, "source": "synthetic_offline_fixture", "disease_codes": [],
                            "doi": "", "title": f"Synthetic offline example paper {index}", "abstract": text})
            decisions.append({"index": index, "output": {"decision": "KEEP", "candidate_relations": [{"evidence_quote": text}]}})
            graphs[index] = {"entities": [
                {"id": "S1", "label": "Symptom", "name": f"Example symptom {index}", "properties": {}},
                {"id": "D1", "label": "Disease", "name": f"Example disease {index}", "properties": {}}],
                "relations": [{"source": "S1", "target": "D1", "relation": "is_symptom_of", "evidence": text}]}
        for name, data in [("articles.json", {"records": records}), ("screening.json", decisions),
                           ("rescreen.json", {"records": [{"index": i, "output": {"decision": "KEEP"}} for i in range(4)]})]:
            (originals / name).write_text(json.dumps(data))
        source, run, clean, out = [root / name for name in ("inputs", "extraction", "cleaning", "training")]
        import_inputs(originals / "articles.json", originals / "screening.json", originals / "rescreen.json", source)
        extraction.prepare(SimpleNamespace(source_dir=source, run_dir=run, scope="all"))
        db = extraction.connect(run)
        for index, graph in graphs.items():
            article = records[index]
            extraction.save_result(db, index, {"status": "success", "attempts": [], "graph": graph,
                "meta": {"served_model": "synthetic_offline_fixture", "entity_count": 2, "relation_count": 1,
                         "abstract_complete": True, "abstract_sha256": hashlib.sha256(article["abstract"].encode()).hexdigest()}})
        db.close()
        finalize(run)
        cleaning.prepare(SimpleNamespace(source_run=run, run_dir=clean))
        db = cleaning.connect(clean)
        for row in db.execute("SELECT * FROM jobs").fetchall():
            graph = cleaning.canonical_ids(extraction.unpacked(row["base_graph"]))
            cleaning.save_review(db, row["article_index"], {"status": "reviewed", "traces": [], "graph": graph,
                "review": {"patch": {"operations": [], "needs_review": False, "review_reason": None},
                           "post_review_deterministic_audit": [], "review_model": "synthetic_offline_fixture"}, "errors": []})
        cleaning.set_meta(db, "phase", "review_complete")
        db.commit()
        db.close()
        training.build(SimpleNamespace(run_dir=clean, output_dir=out,
            tokenizer=ROOT / "models/adapters/qwen3-8b-cot-pro858", cutoff_len=16384, dev_fraction=.25, seed=42))
        manifest = json.loads((out / "training_manifest.json").read_text())
        assert manifest["eligible_samples"] == 4
        assert manifest["train_samples"] == 3 and manifest["dev_samples"] == 1
        assert manifest["length_audit"]["included_over_cutoff"] == 0
        assert manifest["source_extraction_run"] == str(run)
        return {"synthetic_records": 4, "train": 3, "dev": 1, "actual_api_requests": 0,
                "steps": ["input_manifest", "prepare", "simulated_extraction", "finalize",
                          "cleaning", "simulated_semantic_review", "token_audit", "sharegpt_export"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tests", action="store_true")
    parser.add_argument("--no-smoke", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    result = {"package_root": str(ROOT), "file_hashes": 0, "python_files": 0, "status": "pass"}
    manifest = json.loads((ROOT / "BUNDLE_MANIFEST.json").read_text())
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe manifest path")
        target = ROOT / relative
        if not target.is_file() or sha256(target) != entry["sha256"]:
            raise ValueError("file checksum mismatch: " + str(relative))
        result["file_hashes"] += 1
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        result["python_files"] += 1
    for module in ["article_extraction", "article_cleaning", "article_training", "schema_v2",
                   "extraction_schema", "workbook_schema", "icd_api", "training_sanitizer"]:
        importlib.import_module("kg_lora." + module)
    from kg_lora.workbook_schema import compile_workbook
    compiled = json.loads((ROOT / "schemas/v3.2.0/extraction_schema.json").read_text())
    if compile_workbook(ROOT / "schemas/v3.2.0/schema1026.xlsx") != compiled:
        raise ValueError("workbook and compiled extraction schema differ")
    result["schema_workbook_matches_json"] = True
    result["schema_node_types"] = len(compiled["node_types"])
    result["schema_relation_rows"] = len(compiled["relation_rows"])
    result["schema_relation_names"] = len({r["relation"] for r in compiled["relation_rows"]})
    spec = importlib.util.spec_from_file_location("bundle_legacy_policy", ROOT / "scripts/build_output_only_relations_v2.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    legacy = ROOT / "schemas/legacy_training_20260825"
    policy = json.loads((legacy / "relations_v2_active_policy.json").read_text())
    rows, _ = builder.load_policy(legacy / "relations_policy_reconstructed.csv")
    if rows != policy["all_rows"] or builder.build_policy_rows(rows) != policy["active_rows"]:
        raise ValueError("reconstructed CSV differs from frozen legacy training policy")
    result["legacy_policy_reconstruction_matches"] = True
    result["legacy_active_policy_rows"] = len(policy["active_rows"])
    # These integration tests need original datasets/SQLite exports, deliberately
    # not included in a code archive. All remaining test files are self-contained.
    skipped = {"test_schema_v2.py", "test_kg_export.py", "test_kg_viewer_server.py"}
    if not args.no_tests:
        suite = unittest.TestSuite()
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            if path.name not in skipped:
                suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=path.name))
        stream = io.StringIO()
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("network disabled during bundle verification")), contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            checked = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
        if not checked.wasSuccessful():
            sys.stderr.write(stream.getvalue())
            raise SystemExit(1)
        result["unit_tests_passed"] = checked.testsRun
        result["large_data_integration_test_files_not_run"] = sorted(skipped)
    if not args.no_smoke:
        stream = io.StringIO()
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("network disabled during bundle verification")), contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            result["offline_smoke"] = smoke_pipeline()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
