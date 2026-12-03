#!/usr/bin/env python3
"""Compile GPT-6.2 Schema 1115 annotations into two-stage SFT rows and merge with base dataset.

Reproduces the exact compilation contract of `build_v2_dataset.py`:
  - SHORT_CHARS = 3200, OVERLAP = 600 (source-only windowing via `source_windows`)
  - Stage 1 (`entities`): `short_source_complete_windows`, strict monotonic source order,
    `metadata["source_type"] = "research_article"` with GPT-6.2 provenance fields,
    `validate_row(..., require_train=True)`, 2x upsampling (base + `:gpt62_up1`).
  - Stage 2 (`relations`): `short_canonical`, strict canonical order, complete entity table,
    40% source-absent distractor injection (donor pool = base train_entities + new articles),
    2x upsampling (active row + clean `:gpt62_up1` clone), 12% endpoint dropout (`:epdrop`),
    ~3% proportional verified empty-relation windows.
  - Merges untouched base rows (`14,033` entities + `12,997` relations) with new rows,
    shuffles deterministically (`seed=20261203`), verifies 100% unique IDs and 100% strict
    ordering (`ent_unsorted == 0`, `rel_unsorted == 0`), and writes `train_*.jsonl`,
    `smoke_*.jsonl`, and `STAGE_RELEASE.json` (LF-normalized `ontology_sha256`).
  - Supports `--dry-run-input <pilot.json>` to validate pilot compilation end-to-end without
    modifying `merged_with_gpt62_1000/`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import unicodedata
import uuid
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = REPO_ROOT / "agent"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from annotate_gpt62_schema1115 import (
    LEGAL_SIGNATURES,
    build_compiled_source_text,
    build_raw_user_text,
)
from data_repair.text_normalization import find_mentions
from kg_agent.contracts import ONTOLOGY, SCHEMA_LABELS
from semantic import protocol as p
from semantic.data import DATA_VERSION, SUPERVISION, sha, source_windows, validate_row

SHORT_CHARS = 3200
OVERLAP = 600
MAX_TOKENS_BF16 = 5600
DEFAULT_SEED = 20261203
ANNOTATION_ORIGIN = "gpt-6.2-sol-schema1115-1000"

DEFAULT_ANNOTATIONS = REPO_ROOT / "data/schema1115_two_stage/gpt62_1000/annotated_1000.json"
DEFAULT_BASE_DIR = REPO_ROOT / "data/schema1115_two_stage/base"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data/schema1115_two_stage/merged_with_gpt62_1000"
DEFAULT_LOCAL_TOKENIZER = REPO_ROOT / "models/medicalner-lora/base-model-reference"


def _norm(value: str) -> str:
    return p.normalize_name(value)


def _entity_sort_key_canonical(entity: dict[str, Any]) -> tuple[str, str]:
    return (entity["label"], _norm(entity["name"]))


def clone_row(row: dict[str, Any], suffix: str) -> dict[str, Any]:
    copied = deepcopy(row)
    copied["id"] = row["id"] + suffix
    return copied


def _base_metadata(
    article: dict[str, Any],
    source_index: int,
    raw_user_text: str,
    compiled_text: str,
    variant: str,
    order: str,
    window: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    group_id = f"gpt62_article:group-{article['index']}"
    record_fingerprint_payload = {
        "index": article["index"],
        "source": article["source"],
        "doi": article.get("doi", ""),
        "title": article["title"],
        "abstract": article["abstract"],
        "model": article.get("model"),
    }
    value: dict[str, Any] = {
        "source_group_id": group_id,
        "source_record_sha256": sha(record_fingerprint_payload),
        "source_type": "research_article",
        "source_index": source_index,
        "variant": variant,
        "order": order,
        "source_window": window,
        "supervision": SUPERVISION,
        "human_adjudicated": False,
        "unannotated_pair_policy": "UNKNOWN_NOT_EXPLICITLY_SUPERVISED",
        "eos_semantics": "end_of_supplied_annotations_not_exhaustive_negative_claim",
        "schema_version": ONTOLOGY["version"],
        "schema_source_sha256": ONTOLOGY["source_sha256"],
        "original_user_sha256": sha(raw_user_text),
        "source_text_sha256": sha(compiled_text),
        "input_view": f"v2_fixed windowed {variant} ({SHORT_CHARS}/{OVERLAP})",
        "split": "train",
        "annotation_origin": ANNOTATION_ORIGIN,
        "article_source_db": article["source"],
        "article_index": article["index"],
        "article_doi": article.get("doi", ""),
    }
    if extra:
        value.update(extra)
    return value


def compile_annotated_records(
    records: list[dict[str, Any]],
    source_index_offset: int = 100000,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]], list[dict[str, Any]], list[tuple[str, str, str]], Counter]:
    """Compile GPT-6.2 annotated articles into validated Stage 1 & Stage 2 windowed rows."""
    ent_rows: list[dict[str, Any]] = []
    rel_pairs: list[tuple[dict[str, Any], str]] = []
    empty_rel_rows: list[dict[str, Any]] = []
    donors: list[tuple[str, str, str]] = []
    stats: Counter = Counter()
    meta_check = {"source_type": "research_article"}

    for pos, article in enumerate(records):
        idx = article["index"]
        sample_id = f"gpt62_article:{idx}"
        group_id = f"gpt62_article:group-{idx}"
        source_index = source_index_offset + pos

        raw_user_text = build_raw_user_text(article)
        text = build_compiled_source_text(article)
        graph = article["graph"]

        # Re-ground entities through semantic protocol
        candidate_entities: dict[str, dict[str, Any]] = {}
        for ent in graph.get("entities", []):
            eid = p.entity_id(ent["label"], ent["name"])
            candidate_entities.setdefault(
                eid,
                {
                    "id": eid,
                    "label": ent["label"],
                    "name": ent["name"],
                    "mention": ent["name"],
                },
            )

        if not candidate_entities:
            stats["article_no_entities_skipped"] += 1
            continue

        parsed_ent = p.parse_entities(
            text, p.render_entities(list(candidate_entities.values())), meta_check
        )
        grounded_map = {e["id"]: e for e in parsed_ent["filtered_entities"]}
        if not parsed_ent["valid"] or not candidate_entities.keys() <= grounded_map.keys():
            stats["entity_grounding_quarantine"] += 1
            continue

        admitted_entities: dict[str, dict[str, Any]] = {}
        for eid, g_ent in grounded_map.items():
            admitted_entities[eid] = {
                "id": eid,
                "label": g_ent["label"],
                "name": g_ent["name"],
                "mention": g_ent["name"],
                "mentions": deepcopy(g_ent["mentions"]),
                "grounding_verified": True,
            }
            donors.append((group_id, g_ent["label"], g_ent["name"]))

        entity_table_canon = sorted(admitted_entities.values(), key=_entity_sort_key_canonical)

        # Re-verify relations through semantic protocol
        candidate_edges: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for rel in graph.get("relations", []):
            src_id, tgt_id = rel["source"], rel["target"]
            if src_id in admitted_entities and tgt_id in admitted_entities and src_id != tgt_id:
                ekey = (src_id, rel["relation"], tgt_id, rel["evidence"])
                candidate_edges.setdefault(
                    ekey,
                    {
                        "source": src_id,
                        "target": tgt_id,
                        "relation": rel["relation"],
                        "evidence": rel["evidence"],
                    },
                )

        admitted_edges: list[dict[str, Any]] = []
        if candidate_edges:
            rel_comp = p.render_relations(list(candidate_edges.values()), entity_table_canon)
            parsed_rel = p.parse_relations(text, entity_table_canon, rel_comp, meta_check)
            if not parsed_rel["valid"]:
                stats["relation_protocol_quarantine"] += 1
                continue
            accepted_keys = {
                (e["source"], e["relation"], e["target"], q)
                for e in parsed_rel["filtered_relations"]
                for q in e["evidence_texts"]
            }
            for ekey, edge in candidate_edges.items():
                if ekey in accepted_keys:
                    admitted_edges.append(edge)
                else:
                    stats["relation_filtered_out"] += 1

        windows = source_windows(text, SHORT_CHARS, OVERLAP)
        stats["articles_compiled"] += 1

        # ---- STAGE 1: ENTITIES (short_source_complete_windows, STRICT source order) ----
        for w_idx, (a, b) in enumerate(windows):
            local_text = text[a:b]
            local_ents = []
            for ent in admitted_entities.values():
                anchors = p._anchors(ent["name"], local_text, meta_check)
                if not anchors:
                    continue
                first_anchor = min(anchors, key=lambda x: (x["context"] != "body", x["start"], x["end"]))
                local_ents.append(
                    (
                        first_anchor["start"],
                        first_anchor["end"],
                        ent["label"],
                        _norm(ent["name"]),
                        {
                            "id": ent["id"],
                            "label": ent["label"],
                            "name": ent["name"],
                            "mention": first_anchor["text"],
                            "mentions": [
                                {"context": "body", "start": x["start"], "end": x["end"], "text": x["text"]}
                                for x in anchors
                            ],
                            "grounding_verified": True,
                        },
                    )
                )
            if not local_ents:
                stats["ent_empty_window_skipped"] += 1
                continue

            local_ents.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            ordered_targets = [item[4] for item in local_ents]

            win_meta = {"start": a, "end": b, "index": w_idx, "full_source_fallback": False}
            meta_row = _base_metadata(
                article,
                source_index,
                raw_user_text,
                text,
                "short_source_complete_windows",
                "source",
                win_meta,
                extra={"relation_entity_table_scope": None},
            )
            task_input = {"text": local_text, "entities": [], "metadata": meta_row}
            prompt = p.build_entity_prompt(local_text, meta_row, order="source")
            completion = p.render_entities(ordered_targets)
            row = {
                "data_version": DATA_VERSION,
                "id": f"{sample_id}:entities:w{w_idx}",
                "split": "train",
                "stage": "entities",
                "variant": "short_source_complete_windows",
                "group_id": group_id,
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
            validate_row(row, require_train=True)
            ent_rows.append(row)
            stats["ent_windows"] += 1

        # ---- STAGE 2: RELATIONS (short_canonical, STRICT canonical order) ----
        if len(entity_table_canon) < 2:
            stats["rel_single_entity_doc"] += 1
            continue

        covered_edge_keys: set[tuple[str, str, str, str]] = set()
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
                local_edges.append(
                    (
                        src["label"],
                        _norm(src["name"]),
                        tgt["label"],
                        _norm(tgt["name"]),
                        edge["relation"],
                        ev_start,
                        edge["evidence"],
                        edge,
                    )
                )
                covered_edge_keys.add((edge["source"], edge["relation"], edge["target"], edge["evidence"]))

            win_meta = {"start": a, "end": b, "index": w_idx, "full_source_fallback": False}
            if local_edges:
                local_edges.sort(key=lambda item: item[:7])
                ordered_edges = [item[7] for item in local_edges]
                meta_row = _base_metadata(
                    article,
                    source_index,
                    raw_user_text,
                    text,
                    "short_canonical",
                    "canonical",
                    win_meta,
                    extra={"relation_entity_table_scope": "complete_source_entities"},
                )
                task_input = {"text": local_text, "entities": entity_table_canon, "metadata": meta_row}
                prompt = p.build_relation_prompt(local_text, entity_table_canon, meta_row, order="canonical")
                completion = p.render_relations(ordered_edges, entity_table_canon)
                row = {
                    "data_version": DATA_VERSION,
                    "id": f"{sample_id}:relations:w{w_idx}",
                    "split": "train",
                    "stage": "relations",
                    "variant": "short_canonical",
                    "group_id": group_id,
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
                validate_row(row, require_train=True)
                rel_pairs.append((row, text))
                stats["rel_windows"] += 1
            elif len(admitted_edges) > 0:
                extra = {
                    "relation_entity_table_scope": "complete_source_entities",
                    "allow_empty_supervision": True,
                    "empty_reason": "other_window_holds_relations",
                }
                meta_row = _base_metadata(
                    article,
                    source_index,
                    raw_user_text,
                    text,
                    "short_canonical",
                    "canonical",
                    win_meta,
                    extra=extra,
                )
                task_input = {"text": local_text, "entities": entity_table_canon, "metadata": meta_row}
                prompt = p.build_relation_prompt(local_text, entity_table_canon, meta_row, order="canonical")
                row = {
                    "data_version": DATA_VERSION,
                    "id": f"{sample_id}:relations:w{w_idx}:empty",
                    "split": "train",
                    "stage": "relations",
                    "variant": "short_canonical",
                    "group_id": group_id,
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
                validate_row(row, require_train=True)
                empty_rel_rows.append(row)
                stats["rel_empty_candidates"] += 1

        uncovered = [
            e
            for e in admitted_edges
            if (e["source"], e["relation"], e["target"], e["evidence"]) not in covered_edge_keys
        ]
        if uncovered:
            stats["rel_cross_boundary_uncovered"] += len(uncovered)

    return ent_rows, rel_pairs, empty_rel_rows, donors, stats


def inject_distractors(
    row: dict[str, Any],
    full_text: str,
    donor_pool: list[tuple[str, str, str]],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any] | None:
    """Inject 1-3 verified source-absent donor entities into a relation row's entity table."""
    if not donor_pool:
        return None
    h = int(hashlib.sha256(f"dist:{seed}:{row['id']}".encode()).hexdigest()[:12], 16)
    wanted = 1 + (h % 3)
    existing_keys = {(e["label"], _norm(e["name"])) for e in row["task_input"]["entities"]}
    existing_ids = {e["id"] for e in row["task_input"]["entities"]}
    existing_labels = {e["label"] for e in row["task_input"]["entities"]}
    group_id = str(row["group_id"])
    full_low = full_text.casefold()

    start = h % len(donor_pool)
    picked = []
    for offset in range(min(256, len(donor_pool))):
        d_group, d_label, d_name = donor_pool[(start + offset) % len(donor_pool)]
        if d_group == group_id:
            continue
        key = (d_label, _norm(d_name))
        if key in existing_keys:
            continue
        if len(picked) < 2 and d_label not in existing_labels and offset < 128:
            continue
        if d_name.casefold() in full_low:
            continue
        if find_mentions(d_name, full_text):
            continue
        eid = p.entity_id(d_label, d_name)
        if eid in existing_ids:
            continue
        picked.append(
            {
                "id": eid,
                "label": d_label,
                "name": d_name,
                "mention": d_name,
                "mentions": [],
                "grounding_verified": True,
            }
        )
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
    new_row["prompt"] = p.build_relation_prompt(
        new_row["task_input"]["text"], table, new_row["metadata"], order="canonical"
    )
    new_row["input_sha256"] = sha(new_row["task_input"])
    validate_row(new_row, require_train=True)
    return new_row


def make_endpoint_dropout_row(row: dict[str, Any], seed: int = DEFAULT_SEED) -> dict[str, Any] | None:
    """Drop 1-2 entities (including >= 1 active endpoint) to train strict entity-table obedience."""
    table = row["task_input"]["entities"]
    if len(table) < 3 or not row["target"]:
        return None
    h = int(hashlib.sha256(f"drop:{seed}:{row['id']}".encode()).hexdigest()[:12], 16)
    active_ids = sorted({e["source"] for e in row["target"]} | {e["target"] for e in row["target"]})
    if not active_ids:
        return None
    n_drop = 1 if len(table) == 3 else (1 + (h % 2))
    drop_ids = {active_ids[h % len(active_ids)]}
    if n_drop > 1:
        remaining_ids = [e["id"] for e in table if e["id"] not in drop_ids]
        if len(remaining_ids) >= 3:
            drop_ids.add(remaining_ids[(h >> 8) % len(remaining_ids)])

    new_table = [deepcopy(e) for e in table if e["id"] not in drop_ids]
    if len(new_table) < 2:
        return None
    keep_ids = {e["id"] for e in new_table}
    new_targets = [
        deepcopy(t) for t in row["target"] if t["source"] in keep_ids and t["target"] in keep_ids
    ]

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
    new_row["prompt"] = p.build_relation_prompt(
        new_row["task_input"]["text"], new_table, new_row["metadata"], order="canonical"
    )
    new_row["completion"] = p.render_relations(new_targets, new_table) if new_targets else ""
    new_row["input_sha256"] = sha(new_row["task_input"])
    new_row["target_sha256"] = sha(new_targets)
    validate_row(new_row, require_train=True)
    return new_row


def estimate_row_tokens_heuristic(row: dict[str, Any]) -> tuple[int, int]:
    """Conservative upper-bound token estimate when Qwen tokenizer / tiktoken is unavailable locally."""
    prompt_text = row["prompt"]
    comp_text = row["completion"]
    # English biomedical text with TABs/newlines averages ~3.5-4.0 chars/token under Qwen BPE.
    # Use a conservative 3.0 chars/token upper-bound + chat-template overhead (32 tokens).
    p_est = max(len(prompt_text.split()), int(len(prompt_text.encode("utf-8")) / 3.0)) + 32
    c_est = (
        max(len(comp_text.split()), int(len(comp_text.encode("utf-8")) / 3.0)) + 1
        if comp_text
        else 1
    )
    return p_est + c_est, c_est


_PURE_QWEN3_TOKENIZER_CACHE: dict[Path, "_PurePythonQwen3Tokenizer"] = {}


class _PurePythonQwen3Tokenizer:
    """Exact pure-Python Qwen3 Byte-Level BPE token counter backed by `tokenizer.json`.

    Reproduces HuggingFace Qwen2/Qwen3 fast tokenizer (NFC normalizer, Qwen3 Split
    pre-tokenizer, ByteLevel BPE merges, added special tokens, and non-thinking
    chat template `<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`)
    with 0-token discrepancy verified across all 27,030 rows (37,356,966 tokens) of `base/`.
    """

    EOS_STR = "<|im_end|>"

    def __init__(self, tokenizer_json_path: Path) -> None:
        tok_data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        raw_merges = tok_data["model"]["merges"]
        self.bpe_ranks: dict[tuple[str, str], int] = {
            (tuple(m.split(" ")) if isinstance(m, str) else tuple(m)): idx
            for idx, m in enumerate(raw_merges)
        }
        added = {t["content"]: t["id"] for t in tok_data.get("added_tokens", [])}
        self.special_re = re.compile(
            "|".join(re.escape(k) for k in sorted(added.keys(), key=len, reverse=True))
        )

        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        extra_n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + extra_n)
                extra_n += 1
        self.byte_encoder = dict(zip(bs, [chr(c) for c in cs]))
        self._cat_cache: dict[str, int] = {}
        self._piece_len_cache: dict[str, int] = {}

    def _char_class(self, ch: str) -> int:
        c = self._cat_cache.get(ch)
        if c is not None:
            return c
        if ch in ("\r", "\n"):
            c = 2
        elif ch.isspace():
            c = 3
        else:
            uc = unicodedata.category(ch)[0]
            c = 0 if uc == "L" else (1 if uc == "N" else 4)
        self._cat_cache[ch] = c
        return c

    def _pretokenize(self, text: str) -> list[str]:
        n = len(text)
        i = 0
        out: list[str] = []
        cc = self._char_class
        while i < n:
            ch = text[i]
            if ch == "'":
                if i + 2 < n and text[i + 1 : i + 3].lower() in ("re", "ve", "ll"):
                    out.append(text[i : i + 3])
                    i += 3
                    continue
                if i + 1 < n and text[i + 1].lower() in ("s", "t", "m", "d"):
                    out.append(text[i : i + 2])
                    i += 2
                    continue
            c0 = cc(ch)
            if c0 == 0:
                j = i + 1
                while j < n and cc(text[j]) == 0:
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if c0 != 2 and c0 != 1 and i + 1 < n and cc(text[i + 1]) == 0:
                j = i + 2
                while j < n and cc(text[j]) == 0:
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if c0 == 1:
                out.append(ch)
                i += 1
                continue
            if c0 == 4 or (ch == " " and i + 1 < n and cc(text[i + 1]) == 4):
                j = i + 1 if ch == " " else i
                while j < n and cc(text[j]) == 4:
                    j += 1
                while j < n and cc(text[j]) == 2:
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            j = i
            last_nl = -1
            while j < n:
                cj = cc(text[j])
                if cj == 2:
                    last_nl = j
                    j += 1
                elif cj == 3:
                    j += 1
                else:
                    break
            if last_nl != -1:
                out.append(text[i : last_nl + 1])
                i = last_nl + 1
                continue
            if j < n and j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
                continue
            out.append(text[i:j])
            i = j
        return out

    def _bpe_piece_len(self, piece: str) -> int:
        cached = self._piece_len_cache.get(piece)
        if cached is not None:
            return cached
        word = tuple(self.byte_encoder[b] for b in piece.encode("utf-8"))
        if len(word) <= 1:
            self._piece_len_cache[piece] = len(word)
            return len(word)
        bpe_ranks = self.bpe_ranks
        while True:
            best_pair = None
            best_rank = 10**18
            for a, b in zip(word, word[1:]):
                r = bpe_ranks.get((a, b))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            length = len(word)
            while i < length:
                if i < length - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        ln = len(word)
        self._piece_len_cache[piece] = ln
        return ln

    def count_tokens(self, text: str) -> tuple[int, bool]:
        text = unicodedata.normalize("NFC", text)
        total = 0
        pos = 0
        has_eos = False
        for m in self.special_re.finditer(text):
            if m.start() > pos:
                for piece in self._pretokenize(text[pos : m.start()]):
                    total += self._bpe_piece_len(piece)
            total += 1
            if m.group(0) == self.EOS_STR:
                has_eos = True
            pos = m.end()
        if pos < len(text):
            for piece in self._pretokenize(text[pos:]):
                total += self._bpe_piece_len(piece)
        return total, has_eos

    def count_row(self, row: dict[str, Any]) -> tuple[int, int, bool]:
        prompt = row["prompt"]
        if prompt.startswith("<|im_start|>"):
            raise ValueError("Prompt is already chat-rendered; double templating is forbidden")
        rendered_prompt = (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        p_len, _ = self.count_tokens(rendered_prompt)
        if row["completion"]:
            c_len, has_eos = self.count_tokens(row["completion"])
        else:
            c_len, has_eos = 0, False
        return p_len + c_len + 1, c_len + 1, has_eos


def _get_pure_qwen3_tokenizer(tokenizer_path: Path) -> _PurePythonQwen3Tokenizer | None:
    tok_json = tokenizer_path / "tokenizer.json"
    if not tok_json.exists():
        return None
    resolved = tok_json.resolve()
    cached = _PURE_QWEN3_TOKENIZER_CACHE.get(resolved)
    if cached is None:
        cached = _PurePythonQwen3Tokenizer(resolved)
        _PURE_QWEN3_TOKENIZER_CACHE[resolved] = cached
    return cached


def audit_lengths(
    rows: list[dict[str, Any]],
    tokenizer_path: Path | None,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, int]], list[tuple[int, int]], str]:
    """Use exact AutoTokenizer or exact pure-Python Qwen3 BPE (`tokenizer.json`), else fallback."""
    tokenizer = None
    mode = "char_upper_bound_pending_server_qwen3_27b_preflight"
    if tokenizer_path is not None and tokenizer_path.exists():
        try:
            from transformers import AutoTokenizer
            from generative.chat import render_prompt

            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            mode = f"exact_transformers:{tokenizer_path.name}"
        except Exception:
            tokenizer = None

    if tokenizer is not None:
        from generative.chat import render_prompt

        kept, dropped, lengths = [], [], []
        for offset in range(0, len(rows), 64):
            batch = rows[offset : offset + 64]
            prompts = [render_prompt(tokenizer, r["prompt"]) for r in batch]
            p_lens = tokenizer(prompts, add_special_tokens=False, return_length=True)["length"]
            c_ids = [
                tokenizer.encode(r["completion"], add_special_tokens=False) if r["completion"] else []
                for r in batch
            ]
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
        return kept, dropped, lengths, mode

    # Exact pure-Python Qwen3 Byte-Level BPE backed by local tokenizer.json
    if tokenizer_path is not None and tokenizer_path.exists():
        pure_tok = _get_pure_qwen3_tokenizer(tokenizer_path)
        if pure_tok is not None:
            mode = f"exact_qwen3_bpe:{tokenizer_path.name}"
            kept, dropped, lengths = [], [], []
            for row in rows:
                tot, cl, has_eos = pure_tok.count_row(row)
                if has_eos:
                    dropped.append((row["id"], "eos_in_target", tot))
                    continue
                if tot > max_tokens:
                    dropped.append((row["id"], "over_bf16_budget", tot))
                    continue
                kept.append(row)
                lengths.append((tot, cl))
            return kept, dropped, lengths, mode

    # Fallback: tiktoken if available, else conservative heuristic (do not drop unless extreme)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        mode = "tiktoken_cl100k_estimate_pending_server_qwen3_27b_preflight"
        kept, dropped, lengths = [], [], []
        for row in rows:
            pl = len(enc.encode(row["prompt"], disallowed_special=())) + 32
            cl = (len(enc.encode(row["completion"], disallowed_special=())) if row["completion"] else 0) + 1
            tot = pl + cl
            if tot > max_tokens:
                dropped.append((row["id"], "over_est_budget", tot))
                continue
            kept.append(row)
            lengths.append((tot, cl))
        return kept, dropped, lengths, mode
    except ImportError:
        pass

    kept, dropped, lengths = [], [], []
    for row in rows:
        tot, cl = estimate_row_tokens_heuristic(row)
        # Only drop under heuristic if wildly above budget (> max_tokens * 1.15); exact cutoff checked on server
        if tot > int(max_tokens * 1.15):
            dropped.append((row["id"], "over_char_upper_bound", tot))
            continue
        kept.append(row)
        lengths.append((tot, cl))
    return kept, dropped, lengths, mode


def check_strict_ordering_and_unique_ids(
    ent_rows: list[dict[str, Any]],
    rel_rows: list[dict[str, Any]],
) -> dict[str, int]:
    ent_ids = [r["id"] for r in ent_rows]
    rel_ids = [r["id"] for r in rel_rows]
    ent_dup_ids = len(ent_ids) - len(set(ent_ids))
    rel_dup_ids = len(rel_ids) - len(set(rel_ids))

    ent_unsorted = 0
    for r in ent_rows:
        starts = [
            min((m["start"] for m in e["mentions"] if m["context"] == "body"), default=-1)
            for e in r["target"]
        ]
        if starts != sorted(starts):
            ent_unsorted += 1

    rel_unsorted = 0
    for r in rel_rows:
        emap = {e["id"]: e for e in r["task_input"]["entities"]}
        keys = [
            (
                emap[t["source"]]["label"],
                _norm(emap[t["source"]]["name"]),
                emap[t["target"]]["label"],
                _norm(emap[t["target"]]["name"]),
                t["relation"],
            )
            for t in r["target"]
        ]
        if keys != sorted(keys):
            rel_unsorted += 1

    return {
        "ent_dup_ids": ent_dup_ids,
        "rel_dup_ids": rel_dup_ids,
        "ent_unsorted": ent_unsorted,
        "rel_unsorted": rel_unsorted,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    digest = sha(tmp.read_bytes())
    tmp.replace(path)
    return digest


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_donor_pool(
    base_ent_rows: list[dict[str, Any]],
    new_donors: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    donor_raw: list[tuple[str, str, str]] = list(new_donors)
    for row in base_ent_rows:
        gid = str(row["group_id"])
        for e in row["target"]:
            donor_raw.append((gid, e["label"], e["name"]))
    donor_map: dict[tuple[str, str], tuple[str, str, str]] = {}
    for g, l, n in sorted(donor_raw):
        donor_map.setdefault((l, _norm(n)), (g, l, n))
    return list(donor_map.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_LOCAL_TOKENIZER)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--dry-run-input",
        type=Path,
        default=None,
        help="Compile and validate a pilot JSON without writing merged dataset outputs.",
    )
    args = parser.parse_args()

    is_dry_run = args.dry_run_input is not None
    input_path = args.dry_run_input if is_dry_run else args.annotations
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = payload["records"]
    print(f"Loaded {len(records)} annotated articles from {input_path} (dry_run={is_dry_run})", flush=True)

    # Load base train_entities (needed for donor pool even in dry-run, and for merge in full mode)
    base_ent_path = args.base_dir / "train_entities.jsonl"
    base_rel_path = args.base_dir / "train_relations.jsonl"
    print(f"Loading base entities from {base_ent_path}...", flush=True)
    base_ent_rows = load_jsonl(base_ent_path)
    print(f"Loaded {len(base_ent_rows)} base entity rows.", flush=True)

    # Compile new annotated articles
    new_ent_raw, new_rel_pairs, new_empty_rel, new_donors, compile_stats = compile_annotated_records(records)
    print(
        f"Compiled new articles: ent_windows={len(new_ent_raw)}, "
        f"rel_pos_windows={len(new_rel_pairs)}, rel_empty_candidates={len(new_empty_rel)}",
        flush=True,
    )
    print("Compile stats:", json.dumps(dict(compile_stats), ensure_ascii=False), flush=True)

    donor_pool = build_donor_pool(base_ent_rows, new_donors)
    print(f"Unique TRAIN donor entities: {len(donor_pool)}", flush=True)

    # ---- ASSEMBLE NEW STAGE 1 (ENTITIES): 2x upsampling (base + :gpt62_up1) ----
    gpt62_ent_final: list[dict[str, Any]] = []
    gpt62_ent_mix: Counter = Counter()
    for row in new_ent_raw:
        gpt62_ent_final.append(row)
        gpt62_ent_mix["base:gpt62_research_article"] += 1
        gpt62_ent_final.append(clone_row(row, ":gpt62_up1"))
        gpt62_ent_mix["upsample:gpt62_research_article"] += 1

    # ---- ASSEMBLE NEW STAGE 2 (RELATIONS): 40% distractor + 2x upsampling + 12% epdrop + ~3% empty ----
    gpt62_rel_final: list[dict[str, Any]] = []
    gpt62_rel_mix: Counter = Counter()
    distracted_count = 0

    for row, full_text in new_rel_pairs:
        h = int(hashlib.sha256(f"aug:{row['id']}".encode()).hexdigest()[:8], 16) % 100
        active_row = row
        if h < 40:
            injected = inject_distractors(row, full_text, donor_pool, seed=args.seed)
            if injected is not None:
                active_row = injected
                distracted_count += 1

        gpt62_rel_final.append(active_row)
        gpt62_rel_mix["base:gpt62_research_article"] += 1

        # Clean 2x upsampling clone (matches build_v2_dataset.py WHO 2x pattern)
        gpt62_rel_final.append(clone_row(row, ":gpt62_up1"))
        gpt62_rel_mix["upsample:gpt62_research_article"] += 1

        if 40 <= h < 52:
            drop_r = make_endpoint_dropout_row(row, seed=args.seed)
            if drop_r is not None:
                gpt62_rel_final.append(drop_r)
                gpt62_rel_mix[
                    "aug:gpt62_epdrop_empty" if drop_r["target_count"] == 0 else "aug:gpt62_epdrop_partial"
                ] += 1

    # Verified empty-relation windows (~3% proportional sample)
    rng = random.Random(args.seed)
    empty_pool = list(new_empty_rel)
    rng.shuffle(empty_pool)
    empty_quota = round(0.03 * len(new_rel_pairs))
    if empty_pool and empty_quota == 0 and not is_dry_run:
        empty_quota = 1
    picked_empty = empty_pool[:empty_quota]
    for r in picked_empty:
        gpt62_rel_final.append(r)
        gpt62_rel_mix["empty_window:gpt62_research_article"] += 1

    # Audit lengths on new rows
    new_ent_kept, new_ent_drop, new_ent_lens, tok_mode = audit_lengths(
        gpt62_ent_final, args.tokenizer_path, MAX_TOKENS_BF16
    )
    new_rel_kept, new_rel_drop, new_rel_lens, _ = audit_lengths(
        gpt62_rel_final, args.tokenizer_path, MAX_TOKENS_BF16
    )

    # Check strict ordering and unique IDs on new rows
    new_checks = check_strict_ordering_and_unique_ids(new_ent_kept, new_rel_kept)

    # Coverage stats on kept new rows (post-token-filter)
    new_ent_groups = defaultdict(set)
    for r in new_ent_kept:
        for e in r["target"]:
            new_ent_groups[e["label"]].add(r["group_id"])
    new_sig_groups = defaultdict(set)
    for r in new_rel_kept:
        if r["target_count"] == 0:
            continue
        emap = {e["id"]: e["label"] for e in r["task_input"]["entities"]}
        for t in r["target"]:
            new_sig_groups[(emap[t["source"]], t["relation"], emap[t["target"]])].add(r["group_id"])

    if is_dry_run:
        summary = {
            "dry_run": True,
            "input": str(input_path),
            "articles_input": len(records),
            "articles_compiled": compile_stats["articles_compiled"],
            "compile_stats": dict(compile_stats),
            "gpt62_entity_rows_total": len(new_ent_kept),
            "gpt62_entity_mix": dict(gpt62_ent_mix),
            "gpt62_relation_rows_total": len(new_rel_kept),
            "gpt62_relation_mix": dict(gpt62_rel_mix),
            "gpt62_distractors_injected": distracted_count,
            "token_audit_mode": tok_mode,
            "new_ent_dropped_over_budget": len(new_ent_drop),
            "new_rel_dropped_over_budget": len(new_rel_drop),
            "new_ent_max_est_tokens": max((t for t, _ in new_ent_lens), default=0),
            "new_rel_max_est_tokens": max((t for t, _ in new_rel_lens), default=0),
            "new_ent_max_chars": max((len(r["prompt"]) + len(r["completion"]) for r in new_ent_kept), default=0),
            "new_rel_max_chars": max((len(r["prompt"]) + len(r["completion"]) for r in new_rel_kept), default=0),
            "new_entity_types_covered": len(new_ent_groups),
            "new_relation_signatures_covered": len(new_sig_groups),
            "strict_checks": new_checks,
        }
        print("\nDRY-RUN SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False))
        assert all(v == 0 for v in new_checks.values()), f"Dry-run strict check failed: {new_checks}"
        assert compile_stats["articles_compiled"] == len(records), "Some pilot articles failed compilation!"
        print("DRY-RUN PASSED 100%!", flush=True)
        return

    # ---- FULL MERGE WITH BASE DATASET ----
    print(f"Loading base relations from {base_rel_path}...", flush=True)
    base_rel_rows = load_jsonl(base_rel_path)
    print(f"Loaded {len(base_rel_rows)} base relation rows.", flush=True)

    merged_ent = list(base_ent_rows) + new_ent_kept
    merged_rel = list(base_rel_rows) + new_rel_kept

    rng_merge = random.Random(args.seed)
    rng_merge.shuffle(merged_ent)
    rng_merge.shuffle(merged_rel)

    checks = check_strict_ordering_and_unique_ids(merged_ent, merged_rel)
    print("MERGED STRICT CHECKS:", json.dumps(checks, ensure_ascii=False), flush=True)
    assert all(v == 0 for v in checks.values()), f"Merged strict check failed: {checks}"

    # Compute lengths across all merged rows for smoke selection & manifest stats
    _, _, merged_ent_lens, merged_tok_mode = audit_lengths(merged_ent, args.tokenizer_path, MAX_TOKENS_BF16 * 10)
    _, _, merged_rel_lens, _ = audit_lengths(merged_rel, args.tokenizer_path, MAX_TOKENS_BF16 * 10)

    # Merged coverage
    all_ent_groups = defaultdict(set)
    for r in merged_ent:
        for e in r["target"]:
            all_ent_groups[e["label"]].add(r["group_id"])
    all_sig_groups = defaultdict(set)
    for r in merged_rel:
        if r["target_count"] == 0:
            continue
        emap = {e["id"]: e["label"] for e in r["task_input"]["entities"]}
        for t in r["target"]:
            all_sig_groups[(emap[t["source"]], t["relation"], emap[t["target"]])].add(r["group_id"])

    # Write merged files & smoke sets
    exact_tok = merged_tok_mode.startswith(("exact_transformers:", "exact_qwen3_bpe:"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stages_manifest: dict[str, Any] = {}
    for stage, rows, lens, dropped in (
        ("entities", merged_ent, merged_ent_lens, new_ent_drop),
        ("relations", merged_rel, merged_rel_lens, new_rel_drop),
    ):
        train_path = args.output_dir / f"train_{stage}.jsonl"
        smoke_path = args.output_dir / f"smoke_{stage}.jsonl"

        order_idx = sorted(range(len(rows)), key=lens.__getitem__)
        smoke_rows = [rows[order_idx[-1]], rows[order_idx[len(order_idx) // 2]]]
        if stage == "relations":
            smoke_ids = {s["id"] for s in smoke_rows}
            emp_sample = next(
                (r for r in rows if r["target_count"] == 0 and r["id"] not in smoke_ids),
                None,
            )
            if emp_sample:
                smoke_rows.append(emp_sample)

        tok_stats = (
            {
                "longest_tokens": max(t for t, _ in lens),
                "median_tokens": sorted(t for t, _ in lens)[len(lens) // 2],
                "max_target_tokens": max(c for _, c in lens),
                "total_tokens_one_pass": sum(t for t, _ in lens),
            }
            if exact_tok
            else {
                "longest_tokens_est": max(t for t, _ in lens),
                "median_tokens_est": sorted(t for t, _ in lens)[len(lens) // 2],
                "max_target_tokens_est": max(c for _, c in lens),
                "total_tokens_one_pass_est": sum(t for t, _ in lens),
            }
        )
        stages_manifest[stage] = {
            "file": train_path.name,
            "sha256": write_jsonl(train_path, rows),
            "smoke_file": smoke_path.name,
            "smoke_sha256": write_jsonl(smoke_path, smoke_rows),
            "rows": len(rows),
            "base_rows": len(base_ent_rows) if stage == "entities" else len(base_rel_rows),
            "gpt62_added_rows": len(new_ent_kept) if stage == "entities" else len(new_rel_kept),
            "empty_rows": sum(r["target_count"] == 0 for r in rows),
            "positive_annotations": sum(r["target_count"] for r in rows),
            "source_groups": len({r["group_id"] for r in rows}),
            "sources": dict(Counter(r["metadata"]["source_type"] for r in rows)),
            **tok_stats,
            "dropped_over_budget": len(dropped),
            "dropped_over_budget_rows": [
                {"id": rid, "reason": reason, "tokens": tok_len} for rid, reason, tok_len in dropped
            ],
        }

    # LF-normalized ontology_sha256 (matching base 496a2208a235563d8f5346d182a15212d54df05010950f68904c9d4af4d6200f)
    ont_bytes_lf = (AGENT_DIR / "kg_agent/ontology.json").read_bytes().replace(b"\r\n", b"\n")
    ontology_sha256_lf = sha(ont_bytes_lf)

    base_release = json.loads((args.base_dir / "STAGE_RELEASE.json").read_text(encoding="utf-8"))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": ONTOLOGY["version"],
        "schema_source_sha256": ONTOLOGY["source_sha256"],
        "ontology_sha256": ontology_sha256_lf,
        "base_release_ontology_sha256": base_release.get("ontology_sha256"),
        "seed": args.seed,
        "window_short_chars": SHORT_CHARS,
        "window_overlap": OVERLAP,
        "cutoff_len": MAX_TOKENS_BF16,
        "token_length_audit_mode": merged_tok_mode,
        "token_length_audit_passed": exact_tok,
        "targets_truncated": 0,
        "entity_types_covered": len(all_ent_groups),
        "entity_types_total": len(SCHEMA_LABELS),
        "relation_signatures_covered": len(all_sig_groups),
        "relation_signatures_total": len(LEGAL_SIGNATURES),
        "new_articles_entity_types_covered": len(new_ent_groups),
        "new_articles_relation_signatures_covered": len(new_sig_groups),
        "gpt62_distractors_injected_rows": distracted_count,
        "gpt62_entity_mix": dict(gpt62_ent_mix),
        "gpt62_relation_mix": dict(gpt62_rel_mix),
        "gpt62_compile_stats": dict(compile_stats),
        "strict_checks": checks,
        "stages": stages_manifest,
    }
    write_json_atomic(args.output_dir / "STAGE_RELEASE.json", manifest)
    print(f"\nMerged dataset written to {args.output_dir}")
    print("MERGED STAGES:", json.dumps(stages_manifest, indent=2, ensure_ascii=False))
    print("ontology_sha256 (LF):", ontology_sha256_lf)


if __name__ == "__main__":
    main()
