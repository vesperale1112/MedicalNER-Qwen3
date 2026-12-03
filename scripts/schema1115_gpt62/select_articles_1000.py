#!/usr/bin/env python3
"""Select 1,000 clean, deduplicated mental-health journal articles + reserve pool.

Reads `treatment_article_rescreen.json` (`output.decision == "KEEP"`) and streams
`articles.json` line-by-line, excluding all overlap with:
  1. benchmarks/datasets/kg_40/dhy_pilot.json (40 records)
  2. data/treatment_related_articles/screening_review_40/review_articles_original.json (40 records)
  3. data/schema1115_two_stage/base/existing_schema1026_articles_dedup.json (5,754 records)
  4. data/schema1115_two_stage/base/train_entities.jsonl (research_article IDs cross-check)

Applies clinical trial registry filtering (excludes Brief Summary / Detailed
Description registry stubs), requires >= 200-char abstracts, prioritizes formal
DOI-bearing journal articles, deduplicates across databases (cochrane priority,
deterministic tie-breaking between Embase and pubmed), and outputs:
  data/schema1115_two_stage/gpt62_1000/selected_candidates.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import uuid
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTICLES = REPO_ROOT / "data/treatment_related_articles/articles.json"
DEFAULT_RESCREEN = REPO_ROOT / "data/treatment_related_articles/filtering/treatment_article_rescreen.json"
DEFAULT_KG40 = REPO_ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json"
DEFAULT_REVIEW40 = REPO_ROOT / "data/treatment_related_articles/screening_review_40/review_articles_original.json"
DEFAULT_EXISTING_DEDUP = REPO_ROOT / "data/schema1115_two_stage/base/existing_schema1026_articles_dedup.json"
DEFAULT_TRAIN_ENTITIES = REPO_ROOT / "data/schema1115_two_stage/base/train_entities.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data/schema1115_two_stage/gpt62_1000/selected_candidates.json"

DEFAULT_SEED = 20261203
DEFAULT_TARGET_TOTAL = 1000
DEFAULT_COCHRANE_CAP = 16
DEFAULT_RESERVE_PER_MAJOR_DB = 300
MIN_ABSTRACT_CHARS = 200

RECORD_INDEX_PREFIX_RE = re.compile(rb'^\s*\{\s*"index"\s*:\s*(\d+)\s*,')

# ClinicalTrials.gov / registry summary detectors.
# 1. Abstract starts with "Brief Summary" or "Detailed Description" (case-insensitive),
#    including glued forms like "Brief SummaryAlthough...", "Brief Summary* ...", "Brief Summary(..."
REGISTRY_START_RE = re.compile(
    r"^\s*(?:brief\s+summary|detailed\s+description)",
    re.IGNORECASE,
)
# 2. Structured title-case registry heading anywhere in the abstract (avoids normal
#    lowercase prose like "a detailed description of the methods").
REGISTRY_HEADING_RE = re.compile(
    r"(?:^|\n|\s)(?:Brief Summary|Detailed Description)(?:\s*:|\s*\n|(?=[A-Z0-9(\"*•]))"
)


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


def raw_abstract_sha256(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()


def norm_abstract_sha256(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    s = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def is_clinical_trial_registry_summary(abstract: str) -> bool:
    if REGISTRY_START_RE.match(abstract):
        return True
    if REGISTRY_HEADING_RE.search(abstract):
        return True
    return False


def load_exclusions(
    kg40_path: Path,
    review40_path: Path,
    existing_dedup_path: Path,
    train_entities_path: Path,
) -> tuple[dict[str, set], dict[str, Any]]:
    excl = {
        "indices": set(),
        "dois": set(),
        "titles": set(),
        "abstract_shas": set(),
        "norm_abstract_shas": set(),
    }
    per_source_counts: dict[str, Any] = {}

    def add_record(idx: int | None, doi: Any, title: Any, abstract: Any = None, abstract_sha: str | None = None) -> None:
        if idx is not None:
            excl["indices"].add(idx)
        nd = norm_doi(doi)
        if nd:
            excl["dois"].add(nd)
        nt = norm_title(title)
        if nt:
            excl["titles"].add(nt)
        if abstract_sha:
            excl["abstract_shas"].add(abstract_sha)
        if isinstance(abstract, str) and abstract.strip():
            excl["abstract_shas"].add(hashlib.sha256(abstract.encode("utf-8")).hexdigest())
            excl["abstract_shas"].add(raw_abstract_sha256(abstract))
            excl["norm_abstract_shas"].add(norm_abstract_sha256(abstract))

    # 1. kg_40 (dhy_pilot.json)
    kg40 = json.loads(kg40_path.read_text(encoding="utf-8"))
    kg40_records = kg40.get("records", [])
    for rec in kg40_records:
        raw_id = str(rec.get("id", "")).strip()
        idx = int(raw_id) if raw_id.isdigit() else None
        doi = (rec.get("provenance") or {}).get("doi", "")
        title = (rec.get("graph") or {}).get("title", "")
        text = rec.get("text") or ""
        parts = text.split("\n\n", 1)
        text_title = parts[0] if parts else ""
        text_abstract = parts[1] if len(parts) == 2 else ""
        add_record(idx, doi, title, text_abstract)
        if text_title and text_title != title:
            nt2 = norm_title(text_title)
            if nt2:
                excl["titles"].add(nt2)
    per_source_counts["kg_40"] = len(kg40_records)

    # 2. screening_review_40 (review_articles_original.json)
    review40 = json.loads(review40_path.read_text(encoding="utf-8"))
    for rec in review40:
        idx = rec.get("index") if type(rec.get("index")) is int else None
        add_record(idx, rec.get("doi", ""), rec.get("title", ""), rec.get("abstract", ""))
    per_source_counts["screening_review_40"] = len(review40)

    # 3. existing_schema1026_articles_dedup.json (5,754 records)
    existing = json.loads(existing_dedup_path.read_text(encoding="utf-8"))
    existing_records = existing.get("records", [])
    for rec in existing_records:
        idx = rec.get("index") if type(rec.get("index")) is int else None
        add_record(
            idx,
            rec.get("doi", ""),
            rec.get("title", ""),
            abstract_sha=rec.get("abstract_sha256") or None,
        )
    per_source_counts["existing_schema1026_dedup"] = len(existing_records)

    # 4. Cross-check train_entities.jsonl research_article IDs
    train_ra_indices: set[int] = set()
    extra_from_train: set[int] = set()
    with train_entities_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("metadata") or {}).get("source_type") != "research_article":
                continue
            sample_id = str(row.get("source_sample_id") or "")
            if sample_id.startswith("article:"):
                suffix = sample_id.split(":", 1)[1]
                if suffix.isdigit():
                    idx = int(suffix)
                    train_ra_indices.add(idx)
                    if idx not in excl["indices"]:
                        extra_from_train.add(idx)
                        excl["indices"].add(idx)
    per_source_counts["train_entities_research_article_unique_ids"] = len(train_ra_indices)
    per_source_counts["train_entities_extra_indices_not_in_dedup"] = len(extra_from_train)
    per_source_counts["total_excluded_indices"] = len(excl["indices"])
    per_source_counts["total_excluded_dois"] = len(excl["dois"])
    per_source_counts["total_excluded_titles"] = len(excl["titles"])
    per_source_counts["total_excluded_abstract_shas"] = len(excl["abstract_shas"])
    return excl, per_source_counts


def exclusion_reason(rec: dict[str, Any], excl: dict[str, set]) -> str | None:
    idx = rec["index"]
    if idx in excl["indices"]:
        return "excluded_index"
    nd = norm_doi(rec.get("doi", ""))
    if nd and nd in excl["dois"]:
        return "excluded_doi"
    nt = norm_title(rec.get("title", ""))
    if nt and nt in excl["titles"]:
        return "excluded_title"
    abst = rec.get("abstract") or ""
    if abst:
        h_raw = hashlib.sha256(abst.encode("utf-8")).hexdigest()
        h_strip = raw_abstract_sha256(abst)
        h_norm = norm_abstract_sha256(abst)
        if h_raw in excl["abstract_shas"] or h_strip in excl["abstract_shas"]:
            return "excluded_abstract_sha256"
        if h_norm in excl["norm_abstract_shas"]:
            return "excluded_norm_abstract_sha256"
    return None


def dedup_cross_db(candidates: list[dict[str, Any]], seed: int) -> tuple[list[dict[str, Any]], Counter]:
    """Deduplicate across all databases by normalized DOI, normalized title, and abstract SHA256.

    Priority:
      1. `cochrane` always takes priority over other databases (smallest scarce pool).
      2. Between `Embase` and `pubmed`, prefer non-empty DOI first, then use a deterministic
         hash tie-breaker keyed by (seed, index) so neither major DB is systematically biased.
    """
    def priority_key(rec: dict[str, Any]) -> tuple[int, int, str, int]:
        src = rec["source"]
        is_non_cochrane = 0 if src == "cochrane" else 1
        no_doi = 0 if norm_doi(rec.get("doi", "")) else 1
        tie = hashlib.sha256(f"{seed}:dedup:{rec['index']}".encode("utf-8")).hexdigest()
        return (is_non_cochrane, no_doi, tie, rec["index"])

    ordered = sorted(candidates, key=priority_key)
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    seen_absts: set[str] = set()
    kept: list[dict[str, Any]] = []
    dup_stats: Counter = Counter()

    for rec in ordered:
        nd = norm_doi(rec.get("doi", ""))
        nt = norm_title(rec.get("title", ""))
        ha = norm_abstract_sha256(rec.get("abstract", ""))
        if nd and nd in seen_dois:
            dup_stats[f"dup_doi:{rec['source']}"] += 1
            continue
        if nt and nt in seen_titles:
            dup_stats[f"dup_title:{rec['source']}"] += 1
            continue
        if ha and ha in seen_absts:
            dup_stats[f"dup_abstract:{rec['source']}"] += 1
            continue
        if nd:
            seen_dois.add(nd)
        if nt:
            seen_titles.add(nt)
        if ha:
            seen_absts.add(ha)
        kept.append(rec)

    return kept, dup_stats


def compact_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": rec["index"],
        "source": rec["source"],
        "doi": (rec.get("doi") or "").strip(),
        "title": (rec.get("title") or "").strip(),
        "abstract": (rec.get("abstract") or "").strip(),
        "disease_codes": list(rec.get("disease_codes") or []),
    }


def verify_selection(
    primary: list[dict[str, Any]],
    reserve: dict[str, list[dict[str, Any]]],
    excl: dict[str, set],
    target_total: int,
) -> dict[str, Any]:
    all_selected = list(primary)
    for rows in reserve.values():
        all_selected.extend(rows)

    if len(primary) != target_total:
        raise AssertionError(f"Expected {target_total} primary articles, got {len(primary)}")

    seen_indices: set[int] = set()
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()
    seen_absts: set[str] = set()

    for rec in all_selected:
        reason = exclusion_reason(rec, excl)
        if reason is not None:
            raise AssertionError(f"Selected record {rec['index']} overlaps exclusion set: {reason}")
        if is_clinical_trial_registry_summary(rec["abstract"]):
            raise AssertionError(f"Selected record {rec['index']} matched registry summary filter")
        if len(rec["abstract"]) < MIN_ABSTRACT_CHARS:
            raise AssertionError(f"Selected record {rec['index']} abstract shorter than {MIN_ABSTRACT_CHARS}")
        if rec["source"] in {"Embase", "pubmed"} and not norm_doi(rec["doi"]):
            raise AssertionError(f"Selected {rec['source']} record {rec['index']} lacks DOI")

        idx = rec["index"]
        nd = norm_doi(rec["doi"])
        nt = norm_title(rec["title"])
        ha = norm_abstract_sha256(rec["abstract"])

        if idx in seen_indices:
            raise AssertionError(f"Internal duplicate index: {idx}")
        if nd and nd in seen_dois:
            raise AssertionError(f"Internal duplicate DOI: {nd} (index={idx})")
        if nt and nt in seen_titles:
            raise AssertionError(f"Internal duplicate title: {nt} (index={idx})")
        if ha and ha in seen_absts:
            raise AssertionError(f"Internal duplicate abstract: {idx}")

        seen_indices.add(idx)
        if nd:
            seen_dois.add(nd)
        if nt:
            seen_titles.add(nt)
        if ha:
            seen_absts.add(ha)

    return {
        "verified_zero_exclusion_overlap": True,
        "verified_zero_internal_duplicates": True,
        "verified_zero_registry_summaries": True,
        "verified_total_checked": len(all_selected),
        "primary_non_empty_doi": sum(bool(norm_doi(r["doi"])) for r in primary),
        "reserve_non_empty_doi": sum(
            bool(norm_doi(r["doi"])) for rows in reserve.values() for r in rows
        ),
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=DEFAULT_ARTICLES)
    parser.add_argument("--rescreen", type=Path, default=DEFAULT_RESCREEN)
    parser.add_argument("--kg40", type=Path, default=DEFAULT_KG40)
    parser.add_argument("--review40", type=Path, default=DEFAULT_REVIEW40)
    parser.add_argument("--existing-dedup", type=Path, default=DEFAULT_EXISTING_DEDUP)
    parser.add_argument("--train-entities", type=Path, default=DEFAULT_TRAIN_ENTITIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-total", type=int, default=DEFAULT_TARGET_TOTAL)
    parser.add_argument("--cochrane-cap", type=int, default=DEFAULT_COCHRANE_CAP)
    parser.add_argument("--reserve-per-major-db", type=int, default=DEFAULT_RESERVE_PER_MAJOR_DB)
    args = parser.parse_args()

    print("Loading exclusion sets...", flush=True)
    excl, excl_audit = load_exclusions(
        args.kg40, args.review40, args.existing_dedup, args.train_entities
    )
    print("Exclusion audit:", json.dumps(excl_audit, ensure_ascii=False), flush=True)

    print("Loading rescreen KEEP indices...", flush=True)
    rescreen = json.loads(args.rescreen.read_text(encoding="utf-8"))
    keep_indices = {
        rec["index"]
        for rec in rescreen["records"]
        if (rec.get("output") or {}).get("decision") == "KEEP"
    }
    print(f"Rescreen KEEP count: {len(keep_indices)}", flush=True)

    print(f"Streaming {args.articles}...", flush=True)
    filter_stats: Counter = Counter()
    eligible_raw: list[dict[str, Any]] = []
    keep_by_source: Counter = Counter()
    keep_doi_by_source: Counter = Counter()

    with args.articles.open("rb") as handle:
        for line in handle:
            match = RECORD_INDEX_PREFIX_RE.match(line)
            if match is None:
                continue
            idx = int(match.group(1))
            if idx not in keep_indices:
                continue
            stripped = line.strip()
            if stripped.endswith(b","):
                stripped = stripped[:-1].rstrip()
            rec = json.loads(stripped)
            src = str(rec.get("source") or "")
            keep_by_source[src] += 1
            doi_clean = norm_doi(rec.get("doi", ""))
            if doi_clean:
                keep_doi_by_source[src] += 1

            # 1. Exclusion sets
            ex_reason = exclusion_reason(rec, excl)
            if ex_reason is not None:
                filter_stats[f"{ex_reason}:{src}"] += 1
                continue

            # 2. Basic text completeness
            title = (rec.get("title") or "").strip()
            abstract = (rec.get("abstract") or "").strip()
            if not title or not abstract:
                filter_stats[f"empty_title_or_abstract:{src}"] += 1
                continue
            if len(abstract) < MIN_ABSTRACT_CHARS:
                filter_stats[f"short_abstract_lt_{MIN_ABSTRACT_CHARS}:{src}"] += 1
                continue

            # 3. Clinical trial registry summary filter
            if is_clinical_trial_registry_summary(abstract):
                filter_stats[f"registry_summary_filtered:{src}"] += 1
                continue

            # 4. DOI requirement: required for Embase & pubmed; preferred for cochrane
            if src in {"Embase", "pubmed"} and not doi_clean:
                filter_stats[f"missing_doi_dropped:{src}"] += 1
                continue
            if src not in {"cochrane", "Embase", "pubmed"}:
                filter_stats[f"unexpected_source:{src}"] += 1
                continue

            eligible_raw.append(compact_record(rec))
            filter_stats[f"pre_dedup_eligible:{src}"] += 1

    print("Pre-dedup filter stats:", json.dumps(dict(sorted(filter_stats.items())), ensure_ascii=False), flush=True)

    deduped, dup_stats = dedup_cross_db(eligible_raw, seed=args.seed)
    print("Cross-DB dedup stats:", json.dumps(dict(sorted(dup_stats.items())), ensure_ascii=False), flush=True)

    by_source: dict[str, list[dict[str, Any]]] = {"cochrane": [], "Embase": [], "pubmed": []}
    for rec in deduped:
        by_source[rec["source"]].append(rec)

    eligible_after_dedup = {src: len(rows) for src, rows in by_source.items()}
    print("Eligible after cross-DB dedup:", json.dumps(eligible_after_dedup, ensure_ascii=False), flush=True)

    rng = random.Random(args.seed)

    # Cochrane: prioritize DOI-bearing first, keep non-DOI only if needed to reach cap.
    cochrane_doi = sorted([r for r in by_source["cochrane"] if norm_doi(r["doi"])], key=lambda r: r["index"])
    cochrane_nodoi = sorted([r for r in by_source["cochrane"] if not norm_doi(r["doi"])], key=lambda r: r["index"])
    rng.shuffle(cochrane_doi)
    rng.shuffle(cochrane_nodoi)
    cochrane_ordered = cochrane_doi + cochrane_nodoi
    cochrane_primary = cochrane_ordered[: args.cochrane_cap]
    cochrane_reserve = cochrane_ordered[args.cochrane_cap :]

    remaining = args.target_total - len(cochrane_primary)
    n_embase = remaining // 2
    n_pubmed = remaining - n_embase

    embase_pool = sorted(by_source["Embase"], key=lambda r: r["index"])
    pubmed_pool = sorted(by_source["pubmed"], key=lambda r: r["index"])
    rng.shuffle(embase_pool)
    rng.shuffle(pubmed_pool)

    if len(embase_pool) < n_embase + args.reserve_per_major_db:
        raise ValueError(
            f"Not enough eligible Embase articles ({len(embase_pool)}) for {n_embase} + {args.reserve_per_major_db}"
        )
    if len(pubmed_pool) < n_pubmed + args.reserve_per_major_db:
        raise ValueError(
            f"Not enough eligible pubmed articles ({len(pubmed_pool)}) for {n_pubmed} + {args.reserve_per_major_db}"
        )

    embase_primary = embase_pool[:n_embase]
    embase_reserve = embase_pool[n_embase : n_embase + args.reserve_per_major_db]

    pubmed_primary = pubmed_pool[:n_pubmed]
    pubmed_reserve = pubmed_pool[n_pubmed : n_pubmed + args.reserve_per_major_db]

    primary = cochrane_primary + embase_primary + pubmed_primary
    reserve = {
        "cochrane": cochrane_reserve,
        "Embase": embase_reserve,
        "pubmed": pubmed_reserve,
    }

    verification = verify_selection(primary, reserve, excl, args.target_total)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "target_total": args.target_total,
        "cochrane_cap": args.cochrane_cap,
        "reserve_per_major_db": args.reserve_per_major_db,
        "min_abstract_chars": MIN_ABSTRACT_CHARS,
        "summary": {
            "rescreen_keep_total": len(keep_indices),
            "keep_by_source": dict(sorted(keep_by_source.items())),
            "keep_with_doi_by_source": dict(sorted(keep_doi_by_source.items())),
            "eligible_after_cross_db_dedup": eligible_after_dedup,
            "primary_total": len(primary),
            "primary_by_source": dict(Counter(r["source"] for r in primary)),
            "reserve_by_source": {k: len(v) for k, v in reserve.items()},
        },
        "exclusion_audit": excl_audit,
        "filter_audit": dict(sorted(filter_stats.items())),
        "cross_db_dedup_audit": dict(sorted(dup_stats.items())),
        "verification": verification,
        "primary": primary,
        "reserve": reserve,
    }

    write_json_atomic(args.output, payload)
    print(f"\nWrote selection to {args.output}")
    print("SUMMARY:", json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    print("VERIFICATION:", json.dumps(verification, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
