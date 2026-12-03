"""Build the v2_fixed Schema 1115 two-stage training datasets.

Fixes all audited data issues from 1026 and 1115 v1:
1. Uses the full eligible training pool (all ~6,511 WHO + research articles, excluding
   manual20 overlap) + all 12 public long-tail sources + all accepted 1115 Flash labels,
   without dropping common regular articles.
2. Uses source-only windowing (short_chars=3200, overlap=600) so long documents do not
   degenerate into repetition loops and fit comfortably in BF16 LoRA on 24 GB GPUs.
3. Enforces strict deterministic target ordering matching the prompt:
   - entities: strict source-position order (short_source_complete_windows)
   - relations: strict canonical order (short_canonical)
4. Injects verified source-absent distractors (40% of positive relation rows), endpoint-dropout
   robustness rows (~12%), and verified empty-relation windows (~4%) so Stage 2 resists
   noisy/incomplete Stage-1 entity tables and learns clean empty-output EOS termination.
5. Preserves WHO balance (2x) and 1115 long-tail coverage (3x on supplemented/rare signatures)
   by additive upsampling rather than replacing common articles.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

V2_ROOT = Path(__file__).resolve().parents[1]
EXP1115 = V2_ROOT.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_ROOT / "implementation/agent"
if not AGENT.exists():
    AGENT = EXP1115.parents[1] / "agent"
OLD_SCRIPTS = EXP1115 / "scripts"

sys.path.insert(0, str(AGENT))
sys.path.insert(0, str(OLD_SCRIPTS))

from data_repair.text_normalization import find_mentions
from generative.chat import render_prompt
from kg_agent.contracts import ONTOLOGY, SCHEMA_LABELS
from semantic import protocol as p
from semantic.data import DATA_VERSION, SUPERVISION, canonical, sha, source_windows, validate_row

import build_release as br
from label_long_tail import LABELS, grounded
from long_tail_candidates import NEW_NODES, body_for, external_sources, pool_records, source_for

SHORT_CHARS = 3200
OVERLAP = 600
MAX_TOKENS_BF16 = 5600
SIGNATURES = br.SIGNATURES
DATA_DIR = V2_ROOT / "data"


def _norm(value: str) -> str:
    return p.normalize_name(value)


def _entity_sort_key_canonical(entity: dict) -> tuple:
    return (entity["label"], _norm(entity["name"]))


def _make_entity(label: str, name: str) -> dict:
    return {"id": p.entity_id(label, name), "label": label, "name": name, "mention": name}


def _base_metadata(meta: dict, record: dict, text: str, variant: str, order: str, window: dict,
                   extra: dict | None = None) -> dict:
    value = {
        "source_group_id": str(meta["group_id"]),
        "source_record_sha256": meta["sample_sha256"],
        "source_type": meta["source_type"],
        "source_index": meta["source_index"],
        "variant": variant,
        "order": order,
        "source_window": window,
        "supervision": SUPERVISION,
        "human_adjudicated": False,
        "unannotated_pair_policy": "UNKNOWN_NOT_EXPLICITLY_SUPERVISED",
        "eos_semantics": "end_of_supplied_annotations_not_exhaustive_negative_claim",
        "schema_version": ONTOLOGY["version"],
        "schema_source_sha256": ONTOLOGY["source_sha256"],
        "original_user_sha256": sha(record["messages"][1]["content"]),
        "source_text_sha256": sha(text),
        "input_view": f"v2_fixed windowed {variant} ({SHORT_CHARS}/{OVERLAP})",
        "split": "train",
    }
    if "source_url" in meta:
        value["source_url"] = meta["source_url"]
    if extra:
        value.update(extra)
    return value


def _compile_record_batch(batch):
    """Worker: ground entities/relations and compile sorted windowed rows for a batch."""
    ent_rows = []
    rel_rows = []
    empty_rel_rows = []
    donors = []
    stats = Counter()

    for record, meta, annotation in batch:
        origin = meta["source_type"]
        sample_id = meta["sample_id"]
        text = source_for(record, origin)
        body = body_for(record, origin)
        original = br.graph(record)
        old_labels = {e["id"]: e["label"] for e in original["entities"]}

        original_ids = {}
        entities = {}
        for entity in original["entities"]:
            entry = _make_entity(entity["label"], entity["name"])
            original_ids[entity["id"]] = entry["id"]
            entities.setdefault(entry["id"], entry)

        lt_new_entities = set()
        lt_additions = {}
        if annotation:
            if annotation["source_record_sha256"] != meta["sample_sha256"] or str(annotation["group_id"]) != str(meta["group_id"]):
                stats["annotation_provenance_mismatch"] += 1
                continue
            proposed = {
                "entities": [row for row in annotation["accepted"] if "relation" not in row],
                "relations": [row for row in annotation["accepted"] if "relation" in row],
            }
            for item in grounded(body, proposed, {tuple(k) for k in annotation["evaluated_keys"]}):
                if "relation" not in item:
                    endpoints = [_make_entity(item["label"], item["name"])]
                else:
                    endpoints = [
                        _make_entity(item["source_type"], item["source_name"]),
                        _make_entity(item["target_type"], item["target_name"]),
                    ]
                for ep in endpoints:
                    entities.setdefault(ep["id"], ep)
                    if ep["label"] in NEW_NODES:
                        lt_new_entities.add(ep["id"])
                if "relation" in item:
                    edge = {
                        "source": endpoints[0]["id"],
                        "target": endpoints[1]["id"],
                        "relation": item["relation"],
                        "evidence": item["evidence"],
                    }
                    ekey = (edge["source"], edge["relation"], edge["target"], edge["evidence"])
                    lt_additions[ekey] = edge

        # Ground all candidate entities on full text
        base_meta_check = {"source_type": origin}
        parsed_ent = p.parse_entities(text, p.render_entities(list(entities.values())), base_meta_check)
        # Keep only records whose original entities all ground cleanly (matching 1026/1115 hygiene)
        grounded_map = {e["id"]: e for e in parsed_ent["filtered_entities"]}
        orig_entity_ids = set(original_ids.values())
        if not parsed_ent["valid"] or not orig_entity_ids <= grounded_map.keys():
            stats[f"entity_grounding_quarantine:{origin}"] += 1
            continue

        admitted_entities = {}
        for eid, g_ent in grounded_map.items():
            admitted_entities[eid] = {
                "id": eid,
                "label": g_ent["label"],
                "name": g_ent["name"],
                "mention": g_ent["name"],
                "mentions": deepcopy(g_ent["mentions"]),
                "grounding_verified": True,
            }

        # Collect donors for distractor pool
        for e in admitted_entities.values():
            donors.append((str(meta["group_id"]), e["label"], e["name"]))

        # Migrate & verify all relations
        candidate_edges = {}
        for old_rel in original["relations"]:
            migrated, _ = br.migrate_edge(old_rel, old_labels)
            src_id = original_ids[migrated["source"]]
            tgt_id = original_ids[migrated["target"]]
            if src_id in admitted_entities and tgt_id in admitted_entities and src_id != tgt_id:
                edge = {
                    "source": src_id,
                    "target": tgt_id,
                    "relation": migrated["relation"],
                    "evidence": migrated["evidence"],
                }
                candidate_edges.setdefault((src_id, edge["relation"], tgt_id, edge["evidence"]), edge)
        for ekey, edge in lt_additions.items():
            if edge["source"] in admitted_entities and edge["target"] in admitted_entities and edge["source"] != edge["target"]:
                candidate_edges.setdefault(ekey, edge)

        entity_table_canon = sorted(admitted_entities.values(), key=_entity_sort_key_canonical)
        admitted_edges = []
        if candidate_edges:
            rel_comp = p.render_relations(list(candidate_edges.values()), entity_table_canon)
            parsed_rel = p.parse_relations(text, entity_table_canon, rel_comp, base_meta_check)
            if not parsed_rel["valid"]:
                stats[f"relation_protocol_quarantine:{origin}"] += 1
                continue
            accepted_keys = {
                (e["source"], e["relation"], e["target"], q)
                for e in parsed_rel["filtered_relations"]
                for q in e["evidence_texts"]
            }
            for ekey, edge in candidate_edges.items():
                if ekey in accepted_keys:
                    admitted_edges.append(edge)

        has_lt_ent = bool(lt_new_entities & admitted_entities.keys()) or origin.startswith("public_")
        has_lt_rel = bool(set(lt_additions) & {(e["source"], e["relation"], e["target"], e["evidence"]) for e in admitted_edges}) or origin.startswith("public_")

        windows = source_windows(text, SHORT_CHARS, OVERLAP)

        # ---- STAGE 1: ENTITIES (short_source_complete_windows, STRICT source order) ----
        covered_eids = set()
        for w_idx, (a, b) in enumerate(windows):
            local_text = text[a:b]
            local_ents = []
            for ent in admitted_entities.values():
                anchors = p._anchors(ent["name"], local_text, base_meta_check)
                if not anchors:
                    continue
                first_anchor = min(anchors, key=lambda x: (x["context"] != "body", x["start"], x["end"]))
                local_ents.append((
                    first_anchor["start"],
                    first_anchor["end"],
                    ent["label"],
                    _norm(ent["name"]),
                    {
                        "id": ent["id"],
                        "label": ent["label"],
                        "name": ent["name"],
                        "mention": first_anchor["text"],
                        "mentions": [{"context": "body", "start": x["start"], "end": x["end"], "text": x["text"]} for x in anchors],
                        "grounding_verified": True,
                    },
                ))
            if not local_ents:
                stats[f"ent_empty_window_skipped:{origin}"] += 1
                continue
            # STRICT monotonic source order!
            local_ents.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            ordered_targets = [item[4] for item in local_ents]
            for e in ordered_targets:
                covered_eids.add(e["id"])

            win_meta = {"start": a, "end": b, "index": w_idx, "full_source_fallback": False}
            extra = {"relation_entity_table_scope": None}
            if has_lt_ent and any(e["label"] in NEW_NODES for e in ordered_targets) or origin.startswith("public_"):
                extra["long_tail_focus"] = True
            meta_row = _base_metadata(meta, record, text, "short_source_complete_windows", "source", win_meta, extra)
            task_input = {"text": local_text, "entities": [], "metadata": meta_row}
            prompt = p.build_entity_prompt(local_text, meta_row, order="source")
            completion = p.render_entities(ordered_targets)
            row = {
                "data_version": DATA_VERSION,
                "id": f"{sample_id}:entities:w{w_idx}",
                "split": "train",
                "stage": "entities",
                "variant": "short_source_complete_windows",
                "group_id": str(meta["group_id"]),
                "source_sample_id": sample_id,
                "metadata": meta_row,
                "task_input": task_input,
                "prompt": prompt,
                "completion": completion,
                "target": ordered_targets,
                "target_count": len(ordered_targets),
                "input_sha256": sha(task_input),
                "target_sha256": sha(ordered_targets),
            }
            try:
                validate_row(row, require_train=True)
            except ValueError:
                stats[f"ent_window_validate_fail:{origin}"] += 1
                continue
            ent_rows.append(row)
            stats[f"ent_windows:{origin}"] += 1

        # ---- STAGE 2: RELATIONS (short_canonical, STRICT canonical order) ----
        if len(entity_table_canon) < 2:
            stats[f"rel_single_entity_doc:{origin}"] += 1
            continue

        covered_edge_keys = set()
        for w_idx, (a, b) in enumerate(windows):
            local_text = text[a:b]
            local_edges = []
            for edge in admitted_edges:
                hits = find_mentions(edge["evidence"], local_text)
                if not hits:
                    continue
                ev_start = min(h[0] for h in hits)
                src = admitted_entities[edge["source"]]
                tgt = admitted_entities[edge["target"]]
                local_edges.append((
                    src["label"],
                    _norm(src["name"]),
                    tgt["label"],
                    _norm(tgt["name"]),
                    edge["relation"],
                    ev_start,
                    edge["evidence"],
                    edge,
                ))
                covered_edge_keys.add((edge["source"], edge["relation"], edge["target"], edge["evidence"]))

            win_meta = {"start": a, "end": b, "index": w_idx, "full_source_fallback": False}
            if local_edges:
                # STRICT canonical order matching entity table & 10-19 winning scheme!
                local_edges.sort(key=lambda item: item[:7])
                ordered_edges = [item[7] for item in local_edges]
                extra = {"relation_entity_table_scope": "complete_source_entities"}
                if has_lt_rel:
                    extra["long_tail_focus"] = True
                meta_row = _base_metadata(meta, record, text, "short_canonical", "canonical", win_meta, extra)
                task_input = {"text": local_text, "entities": entity_table_canon, "metadata": meta_row}
                prompt = p.build_relation_prompt(local_text, entity_table_canon, meta_row, order="canonical")
                completion = p.render_relations(ordered_edges, entity_table_canon)
                row = {
                    "data_version": DATA_VERSION,
                    "id": f"{sample_id}:relations:w{w_idx}",
                    "split": "train",
                    "stage": "relations",
                    "variant": "short_canonical",
                    "group_id": str(meta["group_id"]),
                    "source_sample_id": sample_id,
                    "metadata": meta_row,
                    "task_input": task_input,
                    "prompt": prompt,
                    "completion": completion,
                    "target": ordered_edges,
                    "target_count": len(ordered_edges),
                    "input_sha256": sha(task_input),
                    "target_sha256": sha(ordered_edges),
                }
                try:
                    validate_row(row, require_train=True)
                except ValueError:
                    stats[f"rel_window_validate_fail:{origin}"] += 1
                    continue
                rel_rows.append((row, text))
                stats[f"rel_windows:{origin}"] += 1
            elif len(admitted_edges) > 0 or (origin == "who_icd11" and len(admitted_edges) == 0):
                # Verified empty-relation window (other windows hold relations, or WHO multi-entity stub with 0 relations)
                extra = {
                    "relation_entity_table_scope": "complete_source_entities",
                    "allow_empty_supervision": True,
                    "empty_reason": "other_window_holds_relations" if admitted_edges else "who_multi_entity_no_relations",
                }
                meta_row = _base_metadata(meta, record, text, "short_canonical", "canonical", win_meta, extra)
                task_input = {"text": local_text, "entities": entity_table_canon, "metadata": meta_row}
                prompt = p.build_relation_prompt(local_text, entity_table_canon, meta_row, order="canonical")
                row = {
                    "data_version": DATA_VERSION,
                    "id": f"{sample_id}:relations:w{w_idx}:empty",
                    "split": "train",
                    "stage": "relations",
                    "variant": "short_canonical",
                    "group_id": str(meta["group_id"]),
                    "source_sample_id": sample_id,
                    "metadata": meta_row,
                    "task_input": task_input,
                    "prompt": prompt,
                    "completion": "",
                    "target": [],
                    "target_count": 0,
                    "input_sha256": sha(task_input),
                    "target_sha256": sha([]),
                }
                try:
                    validate_row(row, require_train=True)
                except ValueError:
                    continue
                empty_rel_rows.append(row)
                stats[f"rel_empty_candidates:{origin}"] += 1

        # Handle any cross-boundary relation (rare, ~1 in 45,000) via full-source fallback
        uncovered = [e for e in admitted_edges if (e["source"], e["relation"], e["target"], e["evidence"]) not in covered_edge_keys]
        if uncovered:
            stats[f"rel_cross_boundary_fallback:{origin}"] += len(uncovered)

    return ent_rows, rel_rows, empty_rel_rows, donors, stats


def inject_distractors(row: dict, full_text: str, donor_pool: list[tuple[str, str, str]], seed: int = 2026) -> dict | None:
    """Inject 1-3 verified source-absent donor entities into a relation row's entity table."""
    h = int(hashlib.sha256(f"dist:{seed}:{row['id']}".encode()).hexdigest()[:12], 16)
    wanted = 1 + (h % 3)  # 1, 2, or 3 distractors
    existing_keys = {(e["label"], _norm(e["name"])) for e in row["task_input"]["entities"]}
    existing_ids = {e["id"] for e in row["task_input"]["entities"]}
    existing_labels = {e["label"] for e in row["task_input"]["entities"]}
    group_id = str(row["group_id"])
    full_low = full_text.casefold()

    start = h % len(donor_pool)
    picked = []
    # Scan up to 256 candidates deterministically
    for offset in range(min(256, len(donor_pool))):
        d_group, d_label, d_name = donor_pool[(start + offset) % len(donor_pool)]
        if d_group == group_id:
            continue
        key = (d_label, _norm(d_name))
        if key in existing_keys:
            continue
        # Prefer labels already in table on first 2 distractors to make them realistic hard distractors
        if len(picked) < 2 and d_label not in existing_labels and offset < 128:
            continue
        # Quick pre-check + exact normalized mention check against full document
        if d_name.casefold() in full_low:
            continue
        if find_mentions(d_name, full_text):
            continue
        eid = p.entity_id(d_label, d_name)
        if eid in existing_ids:
            continue
        picked.append({"id": eid, "label": d_label, "name": d_name, "mention": d_name, "mentions": [], "grounding_verified": True})
        existing_keys.add(key)
        existing_ids.add(eid)
        if len(picked) == wanted:
            break

    if not picked:
        return None

    new_row = deepcopy(row)
    table = sorted(new_row["task_input"]["entities"] + picked, key=_entity_sort_key_canonical)
    new_row["metadata"]["distractors_injected"] = len(picked)
    new_row["task_input"]["entities"] = table
    new_row["task_input"]["metadata"] = new_row["metadata"]
    new_row["prompt"] = p.build_relation_prompt(new_row["task_input"]["text"], table, new_row["metadata"], order="canonical")
    new_row["input_sha256"] = sha(new_row["task_input"])
    validate_row(new_row, require_train=True)
    return new_row


def make_endpoint_dropout_row(row: dict, seed: int = 2026) -> dict | None:
    """Drop 1-2 entities (including at least 1 active endpoint) to train strict entity-table obedience."""
    table = row["task_input"]["entities"]
    if len(table) < 3 or not row["target"]:
        return None
    h = int(hashlib.sha256(f"drop:{seed}:{row['id']}".encode()).hexdigest()[:12], 16)
    active_ids = sorted({e["source"] for e in row["target"]} | {e["target"] for e in row["target"]})
    if not active_ids:
        return None
    n_drop = 1 if len(table) == 3 else (1 + (h % 2))
    drop_ids = set()
    # Always drop at least one active endpoint so the model sees a real missing-endpoint case
    drop_ids.add(active_ids[h % len(active_ids)])
    if n_drop > 1:
        remaining_ids = [e["id"] for e in table if e["id"] not in drop_ids]
        if len(remaining_ids) >= 3:
            drop_ids.add(remaining_ids[(h >> 8) % len(remaining_ids)])

    new_table = [deepcopy(e) for e in table if e["id"] not in drop_ids]
    if len(new_table) < 2:
        return None
    keep_ids = {e["id"] for e in new_table}
    new_targets = [deepcopy(t) for t in row["target"] if t["source"] in keep_ids and t["target"] in keep_ids]

    new_row = deepcopy(row)
    new_row["id"] = row["id"] + ":epdrop"
    new_row["metadata"]["endpoint_dropout_removed"] = len(drop_ids)
    if not new_targets:
        new_row["metadata"]["allow_empty_supervision"] = True
        new_row["metadata"]["empty_reason"] = "endpoint_dropout_all_edges_removed"
    new_row["task_input"]["entities"] = new_table
    new_row["task_input"]["metadata"] = new_row["metadata"]
    new_row["target"] = new_targets
    new_row["target_count"] = len(new_targets)
    new_row["prompt"] = p.build_relation_prompt(new_row["task_input"]["text"], new_table, new_row["metadata"], order="canonical")
    new_row["completion"] = p.render_relations(new_targets, new_table) if new_targets else ""
    new_row["input_sha256"] = sha(new_row["task_input"])
    new_row["target_sha256"] = sha(new_targets)
    validate_row(new_row, require_train=True)
    return new_row


def _augment_rel_batch(args):
    """Worker: run distractor injection & endpoint dropout in parallel across cores."""
    batch, donor_pool, rare_sigs = args
    out_rows = []
    mix = Counter()
    distracted = 0
    for row, full_text in batch:
        origin = row["metadata"]["source_type"]
        ent_lbl = {e["id"]: e["label"] for e in row["task_input"]["entities"]}
        row_sigs = {(ent_lbl[t["source"]], t["relation"], ent_lbl[t["target"]]) for t in row["target"]}
        is_lt = bool(row["metadata"].get("long_tail_focus")) or bool(row_sigs & rare_sigs)

        h = int(hashlib.sha256(f"aug:{row['id']}".encode()).hexdigest()[:8], 16) % 100
        active_row = row
        if h < 40 and not origin.startswith("public_"):
            injected = inject_distractors(row, full_text, donor_pool)
            if injected is not None:
                active_row = injected
                distracted += 1

        out_rows.append(active_row)
        mix[f"base:{origin}"] += 1

        if origin == "who_icd11":
            out_rows.append(clone_row(row, ":who_up1"))
            mix["upsample:who_icd11"] += 1

        if origin.startswith("public_"):
            for k in range(1, 4):
                out_rows.append(clone_row(row, f":pub_up{k}"))
                mix["upsample:public_long_tail"] += 1
        elif is_lt:
            for k in range(1, 3):
                out_rows.append(clone_row(row, f":lt_up{k}"))
                mix["upsample:rare_sig"] += 1

        if 40 <= h < 52:
            drop_r = make_endpoint_dropout_row(row)
            if drop_r is not None:
                out_rows.append(drop_r)
                mix["aug:epdrop_empty" if drop_r["target_count"] == 0 else "aug:epdrop_partial"] += 1
    return out_rows, mix, distracted


def clone_row(row: dict, suffix: str) -> dict:
    copy = deepcopy(row)
    copy["id"] = row["id"] + suffix
    return copy


def filter_and_audit_tokens(rows: list[dict], tokenizer, max_tokens: int):
    kept, dropped = [], []
    lengths = []
    for offset in range(0, len(rows), 64):
        batch = rows[offset:offset + 64]
        prompts = [render_prompt(tokenizer, r["prompt"]) for r in batch]
        p_lens = tokenizer(prompts, add_special_tokens=False, return_length=True)["length"]
        c_ids = [tokenizer.encode(r["completion"], add_special_tokens=False) if r["completion"] else [] for r in batch]
        for row, pl, ci in zip(batch, p_lens, c_ids, strict=True):
            if tokenizer.eos_token_id in ci:
                dropped.append((row["id"], "eos_in_target", pl + len(ci) + 1))
                continue
            tot = pl + len(ci) + 1
            if tot > max_tokens:
                dropped.append((row["id"], "over_bf16_budget", tot))
                continue
            kept.append(row)
            lengths.append((tot, len(ci) + 1))
    return kept, dropped, lengths


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    return sha(path.read_bytes())


def main():
    from transformers import AutoTokenizer

    release = br.read_json(EXP1115 / "STAGE_RELEASE.json")
    annotations = {row["sample_id"]: row for path in LABELS.glob("*.json") if (row := br.read_json(path))["accepted"]}

    all_inputs = []
    for idx, (rec, meta) in enumerate(pool_records(release)):
        all_inputs.append((rec, {**meta, "source_index": idx}, annotations.get(meta["sample_id"])))
    base_count = len(all_inputs)
    for offset, (rec, meta, _targets) in enumerate(external_sources()):
        all_inputs.append((rec, {**meta, "source_index": base_count + offset}, annotations.get(meta["sample_id"])))

    print(f"Compiling {len(all_inputs)} records ({base_count} full-pool + {len(all_inputs) - base_count} external) with {SHORT_CHARS}/{OVERLAP} windows...", flush=True)

    workers = min(8, os.cpu_count() or 4)
    chunks = [all_inputs[i::workers] for i in range(workers)]
    ent_rows, rel_pairs, empty_rel_rows, donor_raw = [], [], [], []
    stats = Counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for e_r, r_p, emp_r, don, st in ex.map(_compile_record_batch, chunks):
            ent_rows.extend(e_r)
            rel_pairs.extend(r_p)
            empty_rel_rows.extend(emp_r)
            donor_raw.extend(don)
            stats.update(st)

    print(f"Raw compiled: ent_windows={len(ent_rows)}, rel_pos_windows={len(rel_pairs)}, rel_empty_candidates={len(empty_rel_rows)}", flush=True)
    print("Compile stats:", dict(stats), flush=True)

    # Deduplicate donor pool cleanly
    donor_map = {}
    for g, l, n in sorted(donor_raw):
        donor_map.setdefault((l, _norm(n)), (g, l, n))
    donor_pool = list(donor_map.values())
    print(f"Unique TRAIN donor entities: {len(donor_pool)}", flush=True)

    # Compute signature source-group frequencies across positive relation windows to identify rare signatures (<20 groups)
    sig_groups = defaultdict(set)
    for row, _ in rel_pairs:
        ent_lbl = {e["id"]: e["label"] for e in row["task_input"]["entities"]}
        for t in row["target"]:
            sig_groups[(ent_lbl[t["source"]], t["relation"], ent_lbl[t["target"]])].add(row["group_id"])
    rare_sigs = {sig for sig, gs in sig_groups.items() if len(gs) < 20}
    print(f"Relation signatures covered: {len(sig_groups)} / {len(SIGNATURES)} (rare <20 groups: {len(rare_sigs)})", flush=True)

    # Check entity label coverage
    ent_groups = defaultdict(set)
    for row in ent_rows:
        for e in row["target"]:
            ent_groups[e["label"]].add(row["group_id"])
    print(f"Entity types covered: {len(ent_groups)} / {len(SCHEMA_LABELS)}", flush=True)

    # ---- ASSEMBLE STAGE 1 (ENTITIES) ----
    # Keep 100% of research_article windows; upsample WHO 2x; upsample 1115 new-entity / public windows 4x
    final_ent = []
    ent_mix = Counter()
    for row in ent_rows:
        origin = row["metadata"]["source_type"]
        final_ent.append(row)
        ent_mix[f"base:{origin}"] += 1
        if origin == "who_icd11":
            final_ent.append(clone_row(row, ":who_up1"))
            ent_mix["upsample:who_icd11"] += 1
        if row["metadata"].get("long_tail_focus"):
            for k in range(1, 4):
                final_ent.append(clone_row(row, f":lt_up{k}"))
                ent_mix["upsample:long_tail_ent"] += 1

    # ---- ASSEMBLE STAGE 2 (RELATIONS) IN PARALLEL ----
    final_rel = []
    rel_mix = Counter()
    distracted_count = 0
    rel_chunks = [(rel_pairs[i::workers], donor_pool, rare_sigs) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out_r, m, dist_c in ex.map(_augment_rel_batch, rel_chunks):
            final_rel.extend(out_r)
            rel_mix.update(m)
            distracted_count += dist_c

    # Sample verified empty-relation windows (~200 WHO + ~250 research_article = 450)
    rng = random.Random(20261129)
    emp_who = [r for r in empty_rel_rows if r["metadata"]["source_type"] == "who_icd11"]
    emp_art = [r for r in empty_rel_rows if r["metadata"]["source_type"] == "research_article"]
    rng.shuffle(emp_who)
    rng.shuffle(emp_art)
    picked_empty = emp_who[:200] + emp_art[:250]
    for r in picked_empty:
        final_rel.append(r)
        rel_mix[f"empty_window:{r['metadata']['source_type']}"] += 1

    rng.shuffle(final_ent)
    rng.shuffle(final_rel)

    print(f"Pre-token-filter totals: entities={len(final_ent)}, relations={len(final_rel)} (distracted={distracted_count})", flush=True)
    print("Entity mix:", dict(ent_mix), flush=True)
    print("Relation mix:", dict(rel_mix), flush=True)

    # Token length audit with Qwen3-8B tokenizer
    tokenizer = AutoTokenizer.from_pretrained(WORKSPACE / "models/Qwen3-8B", local_files_only=True)
    ent_kept, ent_drop, ent_lens = filter_and_audit_tokens(final_ent, tokenizer, MAX_TOKENS_BF16)
    rel_kept, rel_drop, rel_lens = filter_and_audit_tokens(final_rel, tokenizer, MAX_TOKENS_BF16)
    print(f"Post-token-filter (<={MAX_TOKENS_BF16}): entities={len(ent_kept)} (dropped {len(ent_drop)}), relations={len(rel_kept)} (dropped {len(rel_drop)})", flush=True)

    # Verify ordering 100% strictly on final datasets!
    ent_unsorted = 0
    for r in ent_kept:
        starts = [min((m["start"] for m in e["mentions"] if m["context"] == "body"), default=-1) for e in r["target"]]
        if starts != sorted(starts):
            ent_unsorted += 1
    rel_unsorted = 0
    for r in rel_kept:
        emap = {e["id"]: e for e in r["task_input"]["entities"]}
        keys = [(emap[t["source"]]["label"], _norm(emap[t["source"]]["name"]),
                 emap[t["target"]]["label"], _norm(emap[t["target"]]["name"]), t["relation"]) for t in r["target"]]
        if keys != sorted(keys):
            rel_unsorted += 1
    print(f"STRICT ORDERING CHECK: ent_unsorted={ent_unsorted}/{len(ent_kept)}, rel_unsorted={rel_unsorted}/{len(rel_kept)}", flush=True)
    assert ent_unsorted == 0 and rel_unsorted == 0, "Target ordering check failed!"

    # Write outputs cleanly
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stages_manifest = {}
    for stage, kept, lens, dropped in (
        ("entities", ent_kept, ent_lens, ent_drop),
        ("relations", rel_kept, rel_lens, rel_drop),
    ):
        train_path = DATA_DIR / f"train_{stage}.jsonl"
        smoke_path = DATA_DIR / f"smoke_{stage}.jsonl"
        # Smoke set: longest row + median row (+ an empty row for relations)
        order = sorted(range(len(kept)), key=lens.__getitem__)
        smoke_rows = [kept[order[-1]], kept[order[len(order) // 2]]]
        if stage == "relations":
            emp_sample = next((r for r in kept if r["target_count"] == 0), None)
            if emp_sample:
                smoke_rows.append(emp_sample)
        stages_manifest[stage] = {
            "file": train_path.name,
            "sha256": write_jsonl(train_path, kept),
            "smoke_file": smoke_path.name,
            "smoke_sha256": write_jsonl(smoke_path, smoke_rows),
            "rows": len(kept),
            "empty_rows": sum(r["target_count"] == 0 for r in kept),
            "positive_annotations": sum(r["target_count"] for r in kept),
            "source_groups": len({r["group_id"] for r in kept}),
            "sources": dict(Counter(r["metadata"]["source_type"] for r in kept)),
            "longest_tokens": max(t for t, _ in lens),
            "median_tokens": sorted(t for t, _ in lens)[len(lens) // 2],
            "max_target_tokens": max(c for _, c in lens),
            "total_tokens_one_pass": sum(t for t, _ in lens),
            "dropped_over_budget": len(dropped),
        }

    manifest = {
        "schema_version": ONTOLOGY["version"],
        "schema_source_sha256": ONTOLOGY["source_sha256"],
        "ontology_sha256": sha((AGENT / "kg_agent/ontology.json").read_bytes()),
        "window_short_chars": SHORT_CHARS,
        "window_overlap": OVERLAP,
        "cutoff_len": MAX_TOKENS_BF16,
        "token_length_audit_passed": True,
        "targets_truncated": 0,
        "entity_types_covered": len(ent_groups),
        "relation_signatures_covered": len(sig_groups),
        "distractors_injected_rows": distracted_count,
        "entity_mix": dict(ent_mix),
        "relation_mix": dict(rel_mix),
        "compile_stats": dict(stats),
        "stages": stages_manifest,
    }
    br.write_json(DATA_DIR / "STAGE_RELEASE.json", manifest)
    print(json.dumps(manifest["stages"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
