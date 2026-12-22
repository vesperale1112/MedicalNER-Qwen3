#!/usr/bin/env python3
"""Merge rescreen KEEP+REVIEW results with articles.json and deduplicate across databases.

Reads:
  1. data/treatment_related_articles/filtering/treatment_article_rescreen.json
     (records with output.decision in {"KEEP", "REVIEW"}, default: KEEP + REVIEW = 89,127)
  2. data/treatment_related_articles/articles.json (252,502 within-DB deduplicated records)

Cross-database deduplication:
  - Matches duplicates across PubMed / Embase / Cochrane via:
      (a) normalized DOI (exact match, non-empty)
      (b) normalized title (exact match, length >= 15 chars to prevent merging generic titles)
      (c) normalized abstract SHA-256 (exact match, abstract length >= 100 chars)
  - Uses Union-Find so transitive duplicates across 3 databases merge into a single record.
  - Selects the canonical primary record deterministically by priority:
      1. rescreen decision: KEEP > REVIEW
      2. non-empty normalized DOI > empty DOI
      3. source == "cochrane" (scarce systematic review metadata) > longer cleaned abstract
      4. source preference: pubmed > Embase > other
      5. smaller original index (deterministic tie-breaker)
  - Unions disease_codes, merged_indices, merged_sources, and rescreen decisions across duplicates.
  - Tags audit flags (without dropping): is_registry_summary, in_kg40, in_train_base, in_train_gpt62.

Output format:
  - Valid JSON file with top-level summary/audit metadata and a "records" array where each
    article record is serialized on a single line (fast both for full json.load and streaming).
  - Each record includes KG-40-compatible ``id`` and ``text`` (``"{title}\\n\\n{abstract}"``).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import uuid
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTICLES = REPO_ROOT / "data/treatment_related_articles/articles.json"
DEFAULT_RESCREEN = REPO_ROOT / "data/treatment_related_articles/filtering/treatment_article_rescreen.json"
DEFAULT_KG40 = REPO_ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json"
DEFAULT_EXISTING_DEDUP = REPO_ROOT / "data/schema1115_two_stage/base/existing_schema1026_articles_dedup.json"
DEFAULT_GPT62_ANNOTATED = REPO_ROOT / "data/schema1115_two_stage/gpt62_1000/annotated_1000.json"
DEFAULT_OUTPUT = REPO_ROOT / "data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json"
DEFAULT_SUMMARY_OUTPUT = REPO_ROOT / "data/treatment_related_articles/filtering/rescreen_keep_review_dedup_summary.json"

RECORD_INDEX_PREFIX_RE = re.compile(rb'^\s*\{\s*"index"\s*:\s*(\d+)\s*,')

REGISTRY_START_RE = re.compile(
    r"^\s*(?:brief\s+summary|detailed\s+description)",
    re.IGNORECASE,
)
REGISTRY_HEADING_RE = re.compile(
    r"(?:^|\n|\s)(?:Brief Summary|Detailed Description)(?:\s*:|\s*\n|(?=[A-Z0-9(\"*•]))"
)

MIN_DEDUP_TITLE_CHARS = 15
MIN_DEDUP_ABSTRACT_CHARS = 100
MIN_DOI_TITLE_JACCARD = 0.50
MIN_DOI_ABSTRACT_JACCARD = 0.40
MIN_TITLE_ABSTRACT_JACCARD = 0.30
SOURCE_TIE_ORDER = {"cochrane": 0, "pubmed": 1, "Embase": 2}


def _token_set(text: str, max_tokens: int = 80) -> frozenset[str]:
    if not text:
        return frozenset()
    tokens = re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", unicodedata.normalize("NFKC", text).casefold())
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return frozenset(tokens)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def norm_doi(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKC", value).strip().lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    return s.rstrip(" .;,")


def norm_title(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKC", value).casefold()
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def norm_abstract_sha256(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if not s:
        return ""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def is_clinical_trial_registry_summary(abstract: str) -> bool:
    if not abstract:
        return False
    return bool(REGISTRY_START_RE.match(abstract) or REGISTRY_HEADING_RE.search(abstract))


def build_kg40_text(title: str, abstract: str) -> str:
    """Format article text identically to KG-40 (``title\\n\\nabstract``)."""
    t = title.strip()
    a = abstract.strip()
    if t and a:
        return f"{t}\n\n{a}"
    return t or a


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def _load_reference_sets(
    kg40_path: Path | None,
    existing_dedup_path: Path | None,
    gpt62_annotated_path: Path | None,
) -> dict[str, dict[str, set]]:
    refs: dict[str, dict[str, set]] = {
        "kg40": {"indices": set(), "dois": set(), "titles": set()},
        "train_base": {"indices": set(), "dois": set(), "titles": set()},
        "train_gpt62": {"indices": set(), "dois": set(), "titles": set()},
    }

    if kg40_path and kg40_path.is_file():
        kg40 = json.loads(kg40_path.read_text(encoding="utf-8"))
        for rec in kg40.get("records", []):
            raw_id = str(rec.get("id", "")).strip()
            if raw_id.isdigit():
                refs["kg40"]["indices"].add(int(raw_id))
            nd = norm_doi((rec.get("provenance") or {}).get("doi", ""))
            if nd:
                refs["kg40"]["dois"].add(nd)
            title = (rec.get("graph") or {}).get("title", "")
            nt = norm_title(title)
            if nt:
                refs["kg40"]["titles"].add(nt)
            text = rec.get("text") or ""
            first_part = text.split("\n\n", 1)[0]
            nt2 = norm_title(first_part)
            if nt2:
                refs["kg40"]["titles"].add(nt2)

    if existing_dedup_path and existing_dedup_path.is_file():
        existing = json.loads(existing_dedup_path.read_text(encoding="utf-8"))
        for rec in existing.get("records", []):
            idx = rec.get("index")
            if type(idx) is int:
                refs["train_base"]["indices"].add(idx)
            nd = norm_doi(rec.get("doi", ""))
            if nd:
                refs["train_base"]["dois"].add(nd)
            nt = norm_title(rec.get("title", ""))
            if nt:
                refs["train_base"]["titles"].add(nt)

    if gpt62_annotated_path and gpt62_annotated_path.is_file():
        gpt62 = json.loads(gpt62_annotated_path.read_text(encoding="utf-8"))
        items = gpt62.get("records") if isinstance(gpt62, dict) else gpt62
        if isinstance(items, list):
            for rec in items:
                idx = rec.get("index")
                if type(idx) is int:
                    refs["train_gpt62"]["indices"].add(idx)
                nd = norm_doi(rec.get("doi", ""))
                if nd:
                    refs["train_gpt62"]["dois"].add(nd)
                nt = norm_title(rec.get("title", ""))
                if nt:
                    refs["train_gpt62"]["titles"].add(nt)

    return refs


def _matches_ref(rec: dict[str, Any], ref: dict[str, set]) -> bool:
    if rec["index"] in ref["indices"]:
        return True
    nd = norm_doi(rec.get("doi", ""))
    if nd and nd in ref["dois"]:
        return True
    nt = norm_title(rec.get("title", ""))
    if nt and len(nt) >= MIN_DEDUP_TITLE_CHARS and nt in ref["titles"]:
        return True
    return False


def _primary_priority_key(rec: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
    """Smaller tuple = higher priority as canonical representative of a duplicate cluster."""
    decision = rec["rescreen"]["decision"]
    dec_rank = 0 if decision == "KEEP" else 1
    no_doi = 0 if norm_doi(rec.get("doi", "")) else 1
    src = rec.get("source") or ""
    non_cochrane = 0 if src == "cochrane" else 1
    neg_abs_len = -len(rec.get("abstract") or "")
    src_rank = SOURCE_TIE_ORDER.get(src, 99)
    return (dec_rank, no_doi, non_cochrane, neg_abs_len, src_rank, int(rec["index"]))


def deduplicate_and_merge_records(
    raw_records: list[dict[str, Any]],
    refs: dict[str, dict[str, set]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate records across databases safely using Union-Find and merge provenance.

    Guardrails against false merges:
      - Conference supplement abstracts in Embase frequently share a single journal-issue DOI
        across 10-90 distinct studies. Therefore two records sharing ``norm_doi`` are merged
        ONLY when their normalized titles match, their title token Jaccard >= 0.50, or their
        abstract token Jaccard >= 0.40 (and same-source issue-DOI buckets never collapse
        distinct conference abstracts).
      - Two records sharing ``norm_title`` (length >= 15) are merged when they share the same
        non-empty DOI, at least one lacks a DOI, or their abstract token Jaccard >= 0.30
        (preventing unrelated Erratum/Editorial/generic-titled items with distinct DOIs from
        collapsing together).
      - Exact normalized abstract SHA-256 matches (length >= 100) always merge.
    """
    n = len(raw_records)
    uf = _UnionFind(n)

    norm_dois: list[str] = []
    norm_titles: list[str] = []
    title_toks: list[frozenset[str]] = []
    abs_toks: list[frozenset[str]] = []

    doi_buckets: dict[str, list[int]] = defaultdict(list)
    title_buckets: dict[str, list[int]] = defaultdict(list)
    abs_owner: dict[str, int] = {}
    match_reasons: Counter[str] = Counter()
    rejected_collisions: Counter[str] = Counter()

    for i, rec in enumerate(raw_records):
        nd = norm_doi(rec.get("doi", ""))
        nt = norm_title(rec.get("title", ""))
        abstract = rec.get("abstract") or ""
        ha = norm_abstract_sha256(abstract) if len(abstract) >= MIN_DEDUP_ABSTRACT_CHARS else ""

        norm_dois.append(nd)
        norm_titles.append(nt)
        title_toks.append(_token_set(rec.get("title") or ""))
        abs_toks.append(_token_set(abstract))

        if nd:
            doi_buckets[nd].append(i)
        if nt and len(nt) >= MIN_DEDUP_TITLE_CHARS:
            title_buckets[nt].append(i)
        if ha:
            if ha in abs_owner:
                if uf.union(abs_owner[ha], i):
                    match_reasons["matched_abstract"] += 1
            else:
                abs_owner[ha] = i

    # 1. Exact normalized title matches (guard against distinct DOIs with unrelated abstracts)
    for nt, idxs in title_buckets.items():
        if len(idxs) < 2:
            continue
        # Compare within bucket against canonical representatives of each sub-group
        reps: list[int] = []
        for idx in idxs:
            merged_here = False
            for rep in reps:
                same_or_missing_doi = (
                    not norm_dois[idx]
                    or not norm_dois[rep]
                    or norm_dois[idx] == norm_dois[rep]
                )
                abs_sim = _jaccard(abs_toks[idx], abs_toks[rep])
                if (same_or_missing_doi and abs_sim >= 0.15) or abs_sim >= MIN_TITLE_ABSTRACT_JACCARD or (
                    norm_dois[idx] and norm_dois[idx] == norm_dois[rep]
                ):
                    if uf.union(rep, idx):
                        match_reasons["matched_title"] += 1
                    merged_here = True
                    break
                else:
                    rejected_collisions["title_distinct_abstract_and_doi"] += 1
            if not merged_here:
                reps.append(idx)

    # 2. Normalized DOI matches (guard against conference supplement issue DOIs)
    for nd, idxs in doi_buckets.items():
        if len(idxs) < 2:
            continue
        # Fast path: standard 2-3 record cross-DB DOI bucket
        reps = []
        for idx in idxs:
            merged_here = False
            for rep in reps:
                if uf.find(rep) == uf.find(idx):
                    merged_here = True
                    break
                same_title = bool(norm_titles[idx] and norm_titles[idx] == norm_titles[rep])
                t_sim = 1.0 if same_title else _jaccard(title_toks[idx], title_toks[rep])
                if t_sim >= MIN_DOI_TITLE_JACCARD or _jaccard(abs_toks[idx], abs_toks[rep]) >= MIN_DOI_ABSTRACT_JACCARD:
                    if uf.union(rep, idx):
                        match_reasons["matched_doi"] += 1
                    merged_here = True
                    break
            if not merged_here:
                if reps:
                    rejected_collisions["shared_issue_doi_distinct_articles"] += 1
                reps.append(idx)

    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, rec in enumerate(raw_records):
        clusters[uf.find(i)].append(rec)

    merged: list[dict[str, Any]] = []
    cluster_size_dist: Counter[int] = Counter()
    dropped_by_source: Counter[str] = Counter()
    cross_decision_merges = 0

    for members in clusters.values():
        cluster_size_dist[len(members)] += 1
        members_sorted = sorted(members, key=_primary_priority_key)
        primary = members_sorted[0]

        for dup in members_sorted[1:]:
            dropped_by_source[str(dup.get("source") or "unknown")] += 1

        decisions_seen = sorted({m["rescreen"]["decision"] for m in members_sorted})
        if len(decisions_seen) > 1:
            cross_decision_merges += 1

        all_disease_codes = sorted(
            {code for m in members_sorted for code in (m.get("disease_codes") or []) if code}
        )
        all_indices = sorted(int(m["index"]) for m in members_sorted)
        all_sources = sorted({str(m.get("source") or "") for m in members_sorted if m.get("source")})

        # Fill DOI from duplicate if primary somehow lacked it (rare fallback)
        best_doi = (primary.get("doi") or "").strip()
        if not best_doi:
            for m in members_sorted[1:]:
                cand = (m.get("doi") or "").strip()
                if cand:
                    best_doi = cand
                    break

        title = (primary.get("title") or "").strip()
        abstract = (primary.get("abstract") or "").strip()
        text = build_kg40_text(title, abstract)

        flags: dict[str, bool] = {
            "is_registry_summary": is_clinical_trial_registry_summary(abstract),
        }
        if refs is not None:
            flags["in_kg40"] = any(_matches_ref(m, refs["kg40"]) for m in members_sorted)
            flags["in_train_base"] = any(_matches_ref(m, refs["train_base"]) for m in members_sorted)
            flags["in_train_gpt62"] = any(_matches_ref(m, refs["train_gpt62"]) for m in members_sorted)

        merged.append({
            "id": str(primary["index"]),
            "index": int(primary["index"]),
            "source": primary.get("source") or "",
            "doi": best_doi,
            "title": title,
            "abstract": abstract,
            "text": text,
            "disease_codes": all_disease_codes,
            "rescreen_decision": primary["rescreen"]["decision"],
            "rescreen_decisions_merged": decisions_seen,
            "rescreen_phase": primary["rescreen"].get("phase"),
            "rescreen_original_decision": primary["rescreen"].get("original_decision"),
            "rescreen_reason": primary["rescreen"].get("reason"),
            "merged_indices": all_indices,
            "merged_sources": all_sources,
            "duplicate_count": len(members_sorted) - 1,
            "flags": flags,
        })

    # Stable deterministic order by canonical index
    merged.sort(key=lambda r: r["index"])

    audit = {
        "input_records": n,
        "output_unique_records": len(merged),
        "duplicates_removed": n - len(merged),
        "union_match_reasons": dict(sorted(match_reasons.items())),
        "rejected_false_collisions": dict(sorted(rejected_collisions.items())),
        "dropped_duplicate_by_source": dict(sorted(dropped_by_source.items())),
        "cluster_size_distribution": {str(k): v for k, v in sorted(cluster_size_dist.items())},
        "keep_review_cross_merges": cross_decision_merges,
    }
    return merged, audit


def write_corpus_json_streaming(
    output_path: Path,
    header_meta: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    """Write valid JSON with one compact JSON object per line inside ``records``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n", buffering=4 * 1024 * 1024) as handle:
        handle.write("{\n")
        meta_items = list(header_meta.items())
        for key, value in meta_items:
            encoded_val = json.dumps(value, ensure_ascii=False, indent=2)
            indented = encoded_val.replace("\n", "\n  ")
            handle.write(f"  {json.dumps(key)}: {indented},\n")
        handle.write('  "records": [\n')
        last_idx = len(records) - 1
        for i, rec in enumerate(records):
            line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            suffix = "," if i < last_idx else ""
            handle.write(f"    {line}{suffix}\n")
        handle.write("  ]\n}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, output_path)


def build_rescreen_corpus(
    *,
    articles_path: Path = DEFAULT_ARTICLES,
    rescreen_path: Path = DEFAULT_RESCREEN,
    output_path: Path = DEFAULT_OUTPUT,
    summary_output_path: Path | None = DEFAULT_SUMMARY_OUTPUT,
    decisions: tuple[str, ...] = ("KEEP", "REVIEW"),
    kg40_path: Path | None = DEFAULT_KG40,
    existing_dedup_path: Path | None = DEFAULT_EXISTING_DEDUP,
    gpt62_annotated_path: Path | None = DEFAULT_GPT62_ANNOTATED,
) -> dict[str, Any]:
    allowed_decisions = {d.strip().upper() for d in decisions}
    print(f"[1/4] Loading rescreen results from {rescreen_path} (decisions={sorted(allowed_decisions)})...", flush=True)
    rescreen_data = json.loads(rescreen_path.read_text(encoding="utf-8"))
    rescreen_by_index: dict[int, dict[str, Any]] = {}
    decision_counts_input: Counter[str] = Counter()
    for row in rescreen_data.get("records", []):
        out = row.get("output") or {}
        dec = str(out.get("decision") or "").strip().upper()
        if dec not in allowed_decisions:
            continue
        idx = int(row["index"])
        decision_counts_input[dec] += 1
        rescreen_by_index[idx] = {
            "decision": dec,
            "phase": row.get("phase"),
            "original_decision": row.get("original_decision"),
            "reason": out.get("reason"),
        }
    print(
        f"      Selected {len(rescreen_by_index)} rescreen indices: {dict(sorted(decision_counts_input.items()))}",
        flush=True,
    )

    print(f"[2/4] Streaming {articles_path} to join full article records...", flush=True)
    raw_joined: list[dict[str, Any]] = []
    skipped_empty_text = 0
    input_by_source: Counter[str] = Counter()
    matched_indices: set[int] = set()

    with articles_path.open("rb", buffering=8 * 1024 * 1024) as handle:
        for line in handle:
            match = RECORD_INDEX_PREFIX_RE.match(line)
            if match is None:
                continue
            idx = int(match.group(1))
            rs = rescreen_by_index.get(idx)
            if rs is None:
                continue
            stripped = line.strip()
            if stripped.endswith(b","):
                stripped = stripped[:-1].rstrip()
            rec = json.loads(stripped)
            matched_indices.add(idx)
            title = (rec.get("title") or "").strip()
            abstract = (rec.get("abstract") or "").strip()
            if not title and not abstract:
                skipped_empty_text += 1
                continue
            src = str(rec.get("source") or "")
            input_by_source[src] += 1
            raw_joined.append({
                "index": idx,
                "source": src,
                "doi": (rec.get("doi") or "").strip(),
                "title": title,
                "abstract": abstract,
                "disease_codes": list(rec.get("disease_codes") or []),
                "rescreen": rs,
            })

    missing_indices = sorted(set(rescreen_by_index.keys()) - matched_indices)
    print(
        f"      Matched {len(raw_joined)} articles (missing={len(missing_indices)}, skipped_empty={skipped_empty_text})",
        flush=True,
    )

    print("[3/4] Running cross-database deduplication and reference tagging...", flush=True)
    refs = _load_reference_sets(kg40_path, existing_dedup_path, gpt62_annotated_path)
    merged_records, dedup_audit = deduplicate_and_merge_records(raw_joined, refs=refs)

    # Compute rich summary statistics
    out_by_source = Counter(r["source"] for r in merged_records)
    out_by_decision = Counter(r["rescreen_decision"] for r in merged_records)
    flag_counts = Counter()
    text_lens = []
    multi_window_3200 = 0
    has_doi = 0
    for r in merged_records:
        for fk, fv in (r.get("flags") or {}).items():
            if fv:
                flag_counts[fk] += 1
        tlen = len(r["text"])
        text_lens.append(tlen)
        if tlen > 3200:
            multi_window_3200 += 1
        if norm_doi(r.get("doi", "")):
            has_doi += 1

    text_lens_sorted = sorted(text_lens)
    n_out = len(merged_records)

    def _pct(p: float) -> int:
        if not text_lens_sorted:
            return 0
        pos = min(len(text_lens_sorted) - 1, int(len(text_lens_sorted) * p))
        return text_lens_sorted[pos]

    summary = {
        "total_rescreen_selected": len(rescreen_by_index),
        "input_decision_counts": dict(sorted(decision_counts_input.items())),
        "input_matched_articles": len(raw_joined),
        "missing_from_articles_json": len(missing_indices),
        "skipped_empty_text": skipped_empty_text,
        "input_by_source": dict(sorted(input_by_source.items())),
        "output_unique_articles": n_out,
        "output_by_source": dict(sorted(out_by_source.items())),
        "output_by_decision": dict(sorted(out_by_decision.items())),
        "output_with_doi": has_doi,
        "output_flag_counts": dict(sorted(flag_counts.items())),
        "text_length_chars": {
            "min": text_lens_sorted[0] if text_lens_sorted else 0,
            "p50": _pct(0.50),
            "mean": round(sum(text_lens_sorted) / n_out, 1) if n_out else 0.0,
            "p95": _pct(0.95),
            "p99": _pct(0.99),
            "max": text_lens_sorted[-1] if text_lens_sorted else 0,
            "gt_3200_multi_window": multi_window_3200,
        },
    }

    header_meta = {
        "format": "medicalner-corpus-v1",
        "dataset_id": "treatment_related_articles_rescreen_keep_review_dedup",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "text_format": "kg40_title_double_newline_abstract",
        "decisions_included": sorted(allowed_decisions),
        "dedup_policy": {
            "scope": "cross_database_union_find",
            "keys": [
                "normalized_doi",
                f"normalized_title_min_{MIN_DEDUP_TITLE_CHARS}_chars",
                f"normalized_abstract_sha256_min_{MIN_DEDUP_ABSTRACT_CHARS}_chars",
            ],
            "primary_priority": [
                "KEEP > REVIEW",
                "has_doi > no_doi",
                "cochrane > longer_abstract > pubmed > Embase > smaller_index",
            ],
        },
        "sources": {
            "articles_json": str(articles_path),
            "rescreen_json": str(rescreen_path),
        },
        "summary": summary,
        "dedup_audit": dedup_audit,
    }

    print(f"[4/4] Writing {n_out} unique articles to {output_path}...", flush=True)
    write_corpus_json_streaming(output_path, header_meta, merged_records)
    if summary_output_path is not None:
        summary_output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_sum = summary_output_path.with_suffix(".tmp")
        tmp_sum.write_text(json.dumps(header_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_sum, summary_output_path)

    print("DONE!", flush=True)
    print(json.dumps({"summary": summary, "dedup_audit": dedup_audit}, ensure_ascii=False, indent=2), flush=True)
    return header_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--rescreen", type=Path, default=DEFAULT_RESCREEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument(
        "--decisions",
        nargs="+",
        default=["KEEP", "REVIEW"],
        help="Rescreen decisions to include (default: KEEP REVIEW)",
    )
    parser.add_argument("--kg40", type=Path, default=DEFAULT_KG40)
    parser.add_argument("--existing-dedup", type=Path, default=DEFAULT_EXISTING_DEDUP)
    parser.add_argument("--gpt62-annotated", type=Path, default=DEFAULT_GPT62_ANNOTATED)
    args = parser.parse_args()

    build_rescreen_corpus(
        articles_path=args.articles,
        rescreen_path=args.rescreen,
        output_path=args.output,
        summary_output_path=args.summary_output,
        decisions=tuple(args.decisions),
        kg40_path=args.kg40,
        existing_dedup_path=args.existing_dedup,
        gpt62_annotated_path=args.gpt62_annotated,
    )


if __name__ == "__main__":
    main()
