"""Stage 1.5 deterministic within-document entity canonicalization and coreference merging.

Pure Python standard-library module (no dependency on ``benchmarks/``) inserted
between Stage 1 (entity extraction / window merging) and Stage 2 (relation
extraction). Eliminates two inference bottlenecks without extra LLM calls:

1. Appended secondary-language translated abstract sections (e.g., Spanish
   ``Resumen`` / ``Publisher: Introducción: ...``, French ``Résumé``, Portuguese
   ``Resumo``, German ``Zusammenfassung``, Italian ``Riassunto``, Chinese
   ``摘要`` / ``Publisher: 背景：...``) whose entities duplicate the primary
   English abstract.
2. Same-label entity fragmentation (document-anchored abbreviations and codes in
   ``(...)`` / ``[...]``, surface/morphological variants, type-scoped wrapper
   stripping, prose combination-drug definitions, and RxNorm-aligned
   active-moiety / salt / dosage-form coreference under strict clinical safety
   guardrails).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import re
import unicodedata
from typing import Any

from semantic import protocol as p


# ---------------------------------------------------------------------------
# Controlled lexical tables (aligned with verified zero-false-merge L2 rules)
# ---------------------------------------------------------------------------

_QUALIFIER_PREFIXES = (
    "in ", "for ", "with ", "without ", "mainly ", "mostly ", "such as ",
    "e.g.", "i.e.", "range ", "score ", "or ", "and ", "vs ", "versus ",
    "at ", "from ", "to ", "by ", "of ", "on ", "as ", "derived ",
    "defined ", "measured ", "combined ", "source ", "n =", "n=",
    "p =", "p=", "p <", "p<", "p >", "p>",
)

_DOSE_OR_STAT_RE = re.compile(
    r"^\s*(?:[<>≤≥~±]?\s*\d+(?:\.\d+)?\s*"
    r"(?:%|mg|g|ml|mcg|µg|ug|iu|mmhg|kg|cm|mm|meq|mosm|days?|weeks?|months?|years?|hours?|h|d|w|y)"
    r"(?:/[a-z]+)?)\s*$",
    re.IGNORECASE,
)

_STAT_PHRASE_RE = re.compile(
    r"(?:\b95%\s*ci\b|\bci\s*,|\bp\s*[<>=]|\bn\s*=|(?<![a-z])md\s*-?\d)",
    re.IGNORECASE,
)

_NON_PLURAL_SUFFIXES = (
    "ss", "us", "is", "osis", "asis", "itis", "ics", "news", "series",
    "species", "lens", "status", "dosage", "plus", "minus", "versus",
)

_BRACKET_RE = re.compile(r"\(([^()]+)\)|\[([^\[\]]+)\]")
_DASH_RE = re.compile(r"[‐‑‒–—−]")
_SPACE_RE = re.compile(r"\s+")
_NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ROMAN_VERSION_RE = re.compile(r"\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\b", re.IGNORECASE)

_SCALE_TRAILING_WRAPPERS = (
    "total average score",
    "composite t-score",
    "average endpoint score",
    "endpoint score",
    "total score",
    "t-score",
    "average score",
    "score",
    "scale",
    "rating",
    "ratio",
)
_SCALE_PROTECTED_TAILS = ("subscale",)

_DIMENSION_TRAILING_WRAPPERS = (
    "average endpoint score",
    "endpoint score",
    "total score",
    "average score",
    "score",
)

_SYMPTOM_LEADING_WRAPPERS = (
    "symptoms of ",
    "symptom of ",
    "features of ",
    "feature of ",
    "signs of ",
    "sign of ",
)
_SYMPTOM_TRAILING_WRAPPERS = (
    "symptom severity",
    "severity",
    "symptom",
)

_RISK_TRAILING_WRAPPERS = (
    "risk",
)

_INTERVENTION_REDUNDANT_TAILS = frozenset({
    "medication", "medications", "treatment", "treatments", "drug", "drugs", "agent", "agents",
})

_PHARMA_SALTS = frozenset({
    "chloride", "hydrochloride", "hcl", "tartrate", "sulfate", "sulphate",
    "sodium", "potassium", "calcium", "mesylate", "fumarate", "citrate",
    "maleate", "succinate", "phosphate", "bromide", "acetate", "besylate",
    "oxalate", "nitrate", "valerate", "decanoate", "palmitate", "pamoate",
})

_PHARMA_ROUTE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("intranasal", ("nasal spray", "intranasal")),
    ("oral", ("oral tablet", "oral capsule", "oral", "tablet", "capsule")),
    ("parenteral", ("intravenous", "intramuscular", "subcutaneous", "injectable", "injection")),
    ("transdermal", ("transdermal patch", "transdermal", "patch")),
    ("sublingual", ("sublingual",)),
)

_PHARMA_RELEASE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("extended", (
        "extended-release", "extended release",
        "sustained-release", "sustained release",
        "controlled-release", "controlled release",
        "delayed-release", "delayed release",
    )),
    ("immediate", ("immediate-release", "immediate release")),
)

_PHARMA_NON_CONTRAST_MODIFIERS: tuple[str, ...] = (
    "fixed-dose", "fixed dose", "once-daily", "once daily",
    "twice-daily", "twice daily", "twice-weekly", "twice weekly",
    "monotherapy",
)

_GENERIC_DRUG_CLASSES = frozenset({
    "antidepressant", "antidepressants",
    "antipsychotic", "antipsychotics",
    "second-generation antipsychotic", "first-generation antipsychotic",
    "atypical antipsychotic", "typical antipsychotic",
    "diuretic", "diuretics", "loop diuretic", "thiazide diuretic", "thiazide",
    "benzodiazepine", "benzodiazepines",
    "stimulant", "stimulants",
    "anxiolytic", "anxiolytics",
    "mood stabilizer", "mood stabilizers",
    "psychotherapy", "therapy", "treatment", "intervention",
    "medication", "medications", "drug", "drugs", "agent", "agents",
    "placebo", "supplement", "supplements",
})

_NON_DRUG_HYPHEN_PREFIXES = frozenset({
    "anti", "non", "post", "pre", "co", "sub", "inter", "intra", "trans",
    "multi", "poly", "mono", "bi", "tri", "self", "first", "second", "third",
    "short", "medium", "long", "high", "low", "fixed", "once", "twice",
    "active", "standard", "extended", "immediate", "sustained", "controlled",
    "delayed", "open", "double", "single", "alpha", "beta", "gamma", "delta",
})

_PHRASE_ABBR_STOPWORDS = frozenset({
    "in", "on", "at", "to", "of", "or", "as", "by", "an", "no", "vs", "iv", "ii",
})

_ABBR_CONNECTOR_WORDS = frozenset({"of", "and", "in", "for", "the", "to", "on", "with", "by", "or", "a", "an"})

_PROSE_COMBO_STOP_CLAUSE_RE = re.compile(
    r"\b(?:"
    r"with\s+the\s+(?:goal|aim|purpose|objective)\b|"
    r"to\s+(?:reduce|treat|improve|alleviate|prevent|minimize|mitigate|evaluate|assess)\b|"
    r"for\s+the\s+treatment\b|"
    r"for\s+(?:patients|adults|people|individuals)\b|"
    r"in\s+(?:patients|adults|people|individuals)\b|"
    r"versus\b|vs\.?\b|compared\s+(?:to|with)\b"
    r")",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Step 1: Secondary-language translated abstract section detection
# ---------------------------------------------------------------------------

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z]+")
_UNICODE_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_ENGLISH_STOPWORDS = frozenset({
    "the", "and", "of", "in", "to", "with", "for", "was", "were", "is", "are",
    "that", "this", "from", "by", "as", "on", "at", "an", "be", "have", "been",
    "or", "not", "between", "among", "patients", "study", "results", "methods",
    "conclusions", "background", "objective", "objectives", "participants",
})

_NON_ENGLISH_STOPWORDS: dict[str, frozenset[str]] = {
    "es": frozenset({
        "los", "las", "del", "una", "uno", "para", "por", "con", "entre", "que",
        "como", "estos", "estas", "sobre", "desde", "hacia", "mediante", "cual",
        "cuales", "donde", "son", "fue", "fueron", "puede", "pueden", "trastornos",
        "pacientes", "estudio", "resultados", "conclusiones", "métodos", "objetivos",
        "introducción", "resumen", "infancia", "sustancias", "enfermedades",
    }),
    "fr": frozenset({
        "les", "des", "une", "dans", "pour", "avec", "sur", "sont", "était",
        "étaient", "chez", "entre", "cette", "ces", "mais", "aussi", "ainsi",
        "peut", "peuvent", "troubles", "résultats", "méthodes", "objectifs",
        "résumé", "contexte", "étude", "études",
    }),
    "pt": frozenset({
        "dos", "das", "uma", "para", "com", "entre", "como", "sobre", "estes",
        "estas", "pelo", "pela", "foram", "pode", "podem", "transtornos",
        "resultados", "métodos", "objetivos", "introdução", "conclusão",
        "conclusões", "resumo", "estudo", "pacientes",
    }),
    "de": frozenset({
        "der", "die", "das", "den", "dem", "des", "und", "mit", "für", "eine",
        "einer", "eines", "einem", "einen", "nicht", "sind", "wurde", "wurden",
        "bei", "aus", "durch", "über", "zwischen", "ergebnisse", "methoden",
        "hintergrund", "schlussfolgerung", "schlussfolgerungen", "zusammenfassung",
    }),
    "it": frozenset({
        "degli", "delle", "della", "dello", "una", "nel", "nella", "nelle",
        "con", "per", "tra", "fra", "sono", "stato", "stati", "stata", "state",
        "disturbi", "risultati", "metodi", "obiettivi", "introduzione",
        "conclusioni", "riassunto", "pazienti",
    }),
}

# Explicit translated-abstract section headings at start of a line.
_EXPLICIT_SECONDARY_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("es", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Resumen(?:\s+en\s+español)?)\s*(?:[:：]|$|\s+(?=[A-ZÁÉÍÓÚÑ]))", re.MULTILINE | re.IGNORECASE)),
    ("fr", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Résumé(?:\s+en\s+français)?)\s*(?:[:：]|$|\s+(?=[A-ZÀÂÇÉÈÊËÎÏÔÙÛÜ]))", re.MULTILINE | re.IGNORECASE)),
    ("pt", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Resumo(?:\s+em\s+português)?)\s*(?:[:：]|$|\s+(?=[A-ZÁÂÃÉÊÍÓÔÕÚÇ]))", re.MULTILINE | re.IGNORECASE)),
    ("de", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Zusammenfassung)\s*(?:[:：]|$|\s+(?=[A-ZÄÖÜ]))", re.MULTILINE | re.IGNORECASE)),
    ("it", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Riassunto)\s*(?:[:：]|$|\s+(?=[A-ZÀÈÉÌÒÙ]))", re.MULTILINE | re.IGNORECASE)),
    ("zh", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?((?:中文)?摘要)\s*(?:[：:]|$|\s+)", re.MULTILINE)),
    ("es", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Spanish\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
    ("fr", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(French\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
    ("pt", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Portuguese\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
    ("de", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(German\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
    ("it", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Italian\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
    ("zh", re.compile(r"^[ \t]*(?:Publisher\s*:\s*)?(?:#+\s*)?(Chinese\s+(?:Abstract|Summary|Translation))\s*(?:[:：]|$)", re.MULTILINE | re.IGNORECASE)),
)

# Localized structured abstract subheadings (used with PubMed "Publisher:" or standalone translated blocks).
_LOCALIZED_SUBHEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("es", re.compile(r"(?:^|(?<=\s)|(?<=[.。]))(?:Introducción|Antecedentes|Objetivos?|Métodos?|Material\s+y\s+métodos|Resultados?|Conclusi(?:ón|ones)|Discusión)\s*:", re.IGNORECASE)),
    ("fr", re.compile(r"(?:^|(?<=\s)|(?<=[.。]))(?:Contexte|Objectifs?|Méthodes?|Résultats?|Conclusion)\s*:", re.IGNORECASE)),
    ("pt", re.compile(r"(?:^|(?<=\s)|(?<=[.。]))(?:Introdução|Antecedentes|Objetivos?|Métodos?|Resultados?|Conclus(?:ão|ões))\s*:", re.IGNORECASE)),
    ("de", re.compile(r"(?:^|(?<=\s)|(?<=[.。]))(?:Hintergrund|Einleitung|Ziel(?:e|setzung)?|Method(?:en|ik)|Ergebnisse|Schlussfolgerung(?:en)?|Fazit)\s*:", re.IGNORECASE)),
    ("it", re.compile(r"(?:^|(?<=\s)|(?<=[.。]))(?:Introduzione|Obiettiv[io]|Metodi|Risultati|Conclusioni)\s*:", re.IGNORECASE)),
    ("zh", re.compile(r"(?:^|(?<=\s)|(?<=[。！？.]))(?:背景|目的|方法|结果|结论|摘要)\s*[：:]")),
)

_PUBLISHER_PREFIX_RE = re.compile(r"^[ \t]*Publisher\s*:\s*", re.IGNORECASE)

_ENGLISH_SECTION_RESUME_RE = re.compile(
    r"^[ \t]*(?:TRIAL\s+REGISTRATION|CLINICAL\s+TRIAL\s+REGISTRATION|FUNDING|"
    r"KEYWORDS|ABBREVIATIONS|CONFLICTS?\s+OF\s+INTEREST|ACKNOWLEDGMENTS?|"
    r"ENGLISH\s+ABSTRACT|ABSTRACT)\s*:",
    re.IGNORECASE,
)


def _letter_stats(text: str) -> tuple[int, int, int]:
    """Return ``(total_letters, ascii_letters, cjk_chars)``."""
    cjk = len(_CJK_RE.findall(text))
    ascii_letters = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    total_letters = sum(1 for ch in text if ch.isalpha())
    return total_letters, ascii_letters, cjk


def _looks_substantive_english(text: str) -> bool:
    """Return True when ``text`` contains a substantive primary English passage."""
    stripped = text.strip()
    if len(stripped) < 80:
        return False
    total_letters, ascii_letters, cjk = _letter_stats(stripped)
    if total_letters < 60:
        return False
    if cjk / max(1, total_letters) >= 0.05:
        return False
    if ascii_letters / max(1, total_letters) < 0.85:
        return False
    words = [w.lower() for w in _ASCII_WORD_RE.findall(stripped)]
    if len(words) < 15:
        return False
    en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    if en_hits < 3:
        return False
    best_non_en = max(
        sum(1 for w in words if w in sw)
        for sw in _NON_ENGLISH_STOPWORDS.values()
    )
    return en_hits >= best_non_en * 1.5


def _detect_non_english_language(block_text: str) -> str | None:
    """Classify a candidate paragraph as a specific non-English language, or None if English/ambiguous."""
    stripped = block_text.strip()
    if not stripped:
        return None
    total_letters, _, cjk = _letter_stats(stripped)
    if cjk >= 8 and (cjk / max(1, total_letters)) >= 0.20:
        return "zh"

    words = [w.lower() for w in _UNICODE_WORD_RE.findall(stripped)]
    en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)

    best_lang: str | None = None
    best_score = 0
    for lang, sw in _NON_ENGLISH_STOPWORDS.items():
        hits = sum(1 for w in words if w in sw)
        if hits > best_score:
            best_score = hits
            best_lang = lang

    sub_lang: str | None = None
    sub_count = 0
    for lang, pat in _LOCALIZED_SUBHEADER_PATTERNS:
        cnt = len(pat.findall(stripped))
        if cnt > sub_count:
            sub_count = cnt
            sub_lang = lang

    if sub_lang == "zh" and cjk >= 4:
        return "zh"
    if best_lang and best_score >= 3 and best_score > en_hits:
        return best_lang
    if sub_lang and sub_count >= 2 and en_hits <= max(2, best_score):
        return sub_lang
    if sub_lang and sub_count >= 1 and best_lang == sub_lang and best_score >= 2 and best_score >= en_hits:
        return sub_lang
    return None


def _split_document_blocks(text: str) -> list[tuple[int, int]]:
    """Split text into paragraph/section blocks preserving exact ``(start, end)`` offsets.

    Splits on blank lines AND before line-start explicit translated headers or
    ``Publisher:`` lines so single-newline layouts are handled seamlessly.
    """
    if not text:
        return []

    cut_points: set[int] = {0, len(text)}
    for m in re.finditer(r"\r?\n[ \t]*\r?\n+", text):
        cut_points.add(m.end())

    for _, pat in _EXPLICIT_SECONDARY_HEADER_PATTERNS:
        for m in pat.finditer(text):
            if m.start() > 0:
                cut_points.add(m.start())

    for m in re.finditer(r"(?m)^[ \t]*Publisher\s*:", text, re.IGNORECASE):
        if m.start() > 0:
            cut_points.add(m.start())

    for m in re.finditer(
        r"(?m)^[ \t]*(?:TRIAL\s+REGISTRATION|CLINICAL\s+TRIAL\s+REGISTRATION|"
        r"ENGLISH\s+ABSTRACT|KEYWORDS|FUNDING)\s*:",
        text,
        re.IGNORECASE,
    ):
        if m.start() > 0:
            cut_points.add(m.start())

    ordered = sorted(cut_points)
    blocks: list[tuple[int, int]] = []
    for a, b in zip(ordered, ordered[1:]):
        if text[a:b].strip():
            blocks.append((a, b))
    return blocks


def detect_secondary_language_spans(text: str) -> list[dict[str, Any]]:
    """Detect appended secondary-language translated abstract sections after a primary English body.

    Returns a list of ``{"start": int, "end": int, "language": str, "marker": str}``
    dicts. Returns ``[]`` for monolingual English or monolingual non-English texts.
    """
    if not text or not text.strip():
        return []

    blocks = _split_document_blocks(text)
    if len(blocks) < 2:
        return []

    raw_spans: list[dict[str, Any]] = []
    primary_blocks: list[str] = []
    primary_english_seen = False
    active_lang: str | None = None
    active_marker: str | None = None

    for start, end in blocks:
        block = text[start:end]

        # Must already have a substantive English primary section before filtering anything.
        if not primary_english_seen:
            primary_blocks.append(block)
            if _looks_substantive_english("\n\n".join(primary_blocks)):
                primary_english_seen = True
            continue

        if _ENGLISH_SECTION_RESUME_RE.match(block):
            active_lang = None
            active_marker = None
            primary_blocks.append(block)
            continue

        # 1. Explicit translated-abstract heading (Resumen, Résumé, Resumo, 摘要, etc.)
        matched_header: tuple[str, str] | None = None
        for lang, pat in _EXPLICIT_SECONDARY_HEADER_PATTERNS:
            m = pat.match(block)
            if m:
                matched_header = (lang, m.group(1).strip())
                break

        if matched_header is not None:
            lang, marker = matched_header
            # Guard against rare English prose false positive if the block is long and clearly English.
            body_after_hdr = block[block.find(marker) + len(marker):].lstrip(" :：\t\r\n")
            if body_after_hdr and _looks_substantive_english(body_after_hdr) and _detect_non_english_language(body_after_hdr) is None:
                active_lang = None
                active_marker = None
                primary_blocks.append(block)
                continue
            raw_spans.append({"start": start, "end": end, "language": lang, "marker": marker})
            active_lang = lang
            active_marker = marker
            continue

        # 2. PubMed "Publisher:" translated paragraph (e.g., "Publisher: Introducción: ...", "Publisher: 背景：...")
        if _PUBLISHER_PREFIX_RE.match(block):
            after_pub = _PUBLISHER_PREFIX_RE.sub("", block, count=1)
            detected = _detect_non_english_language(after_pub)
            if detected is not None:
                raw_spans.append({
                    "start": start,
                    "end": end,
                    "language": detected,
                    "marker": f"Publisher ({detected})",
                })
                active_lang = detected
                active_marker = f"Publisher ({detected})"
                continue
            active_lang = None
            active_marker = None
            primary_blocks.append(block)
            continue

        # 3. Continuation of an active explicit translated section (e.g., multi-paragraph Resumen)
        if active_lang is not None:
            detected = _detect_non_english_language(block)
            if detected is not None or (not _looks_substantive_english(block) and len(block.strip()) < 160):
                lang_used = detected or active_lang
                raw_spans.append({
                    "start": start,
                    "end": end,
                    "language": lang_used,
                    "marker": active_marker or lang_used,
                })
                active_lang = lang_used
                continue
            active_lang = None
            active_marker = None

        # 4. Standalone clearly non-English structured abstract paragraph after English body
        detected = _detect_non_english_language(block)
        if detected is not None:
            has_localized_sub = any(
                lang == detected and pat.search(block)
                for lang, pat in _LOCALIZED_SUBHEADER_PATTERNS
            )
            if has_localized_sub or detected == "zh":
                raw_spans.append({
                    "start": start,
                    "end": end,
                    "language": detected,
                    "marker": f"localized_section ({detected})",
                })
                active_lang = detected
                active_marker = f"localized_section ({detected})"
                continue

        primary_blocks.append(block)

    # Coalesce adjacent spans of the same language.
    merged_spans: list[dict[str, Any]] = []
    for sp in raw_spans:
        if (
            merged_spans
            and merged_spans[-1]["language"] == sp["language"]
            and not text[merged_spans[-1]["end"]:sp["start"]].strip()
        ):
            merged_spans[-1]["end"] = sp["end"]
        else:
            merged_spans.append(dict(sp))
    return merged_spans


def _mask_secondary_spans(text: str, spans: list[dict[str, Any]]) -> str:
    """Return primary-language text with secondary-language spans replaced by newlines."""
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for sp in spans:
        a, b = sp["start"], sp["end"]
        if a > cursor:
            parts.append(text[cursor:a])
        parts.append("\n\n")
        cursor = max(cursor, b)
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def _anchor_in_spans(anchor: Mapping[str, Any], spans: list[dict[str, Any]]) -> bool:
    """Return True if a single anchor is a body span completely inside a secondary-language span."""
    ctx = anchor.get("context", "body")
    if ctx != "body":
        return False
    start = anchor.get("start")
    end = anchor.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        return False
    return any(sp["start"] <= start and end <= sp["end"] for sp in spans)


def _is_secondary_language_only_entity(
    entity: Mapping[str, Any],
    text: str,
    secondary_spans: list[dict[str, Any]],
) -> bool:
    """Return True iff every mention and canonical anchor lies strictly inside secondary-language spans."""
    if not secondary_spans:
        return False

    mentions = entity.get("mentions")
    canon_anchors = entity.get("canonical_name_anchors")
    anchors: list[Mapping[str, Any]] = []
    if isinstance(mentions, list):
        anchors.extend(a for a in mentions if isinstance(a, Mapping))
    if isinstance(canon_anchors, list):
        anchors.extend(a for a in canon_anchors if isinstance(a, Mapping))

    if anchors:
        return all(_anchor_in_spans(anchor, secondary_spans) for anchor in anchors)

    # Fallback for lightweight entity dicts without pre-grounded anchors:
    # check literal case-insensitive occurrences of entity["name"] in text.
    name = str(entity.get("name", "")).strip()
    if not name:
        return False
    matches = list(re.finditer(re.escape(name), text, re.IGNORECASE))
    if not matches:
        return False
    return all(
        any(sp["start"] <= m.start() and m.end() <= sp["end"] for sp in secondary_spans)
        for m in matches
    )


# ---------------------------------------------------------------------------
# Step 2: Same-label normalization, abbreviation/code/prose extraction & L2 signatures
# ---------------------------------------------------------------------------

def normalize_basic(value: str) -> str:
    return p.normalize_name(value)


def _fold_diacritics(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_surface(value: str) -> str:
    """Mild punctuation/dash/slash/plus/whitespace normalization without changing meaning."""
    text = unicodedata.normalize("NFKC", value)
    text = _DASH_RE.sub("-", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s*\+\s*", " + ", text)
    text = _SPACE_RE.sub(" ", text).strip().casefold()
    return text


def _singularize_word(word: str) -> str:
    if len(word) <= 3 or not word.isalpha():
        return word
    if any(word.endswith(suf) for suf in _NON_PLURAL_SUFFIXES):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("as", "es", "is", "os", "us")):
        return word[:-1]
    if word.endswith("es") and len(word) > 4 and not word.endswith(("oes", "ees")):
        return word[:-1]
    return word


def normalize_morph(value: str) -> str:
    text = normalize_surface(value)
    tokens = text.split()
    if len(tokens) > 1 and tokens[0] in ("the", "a", "an"):
        tokens = tokens[1:]
    if not tokens:
        return text
    last = tokens[-1]
    if "-" in last:
        parts = last.split("-")
        parts[-1] = _singularize_word(parts[-1])
        tokens[-1] = "-".join(parts)
    else:
        tokens[-1] = _singularize_word(last)
    return " ".join(tokens)


def _hyphen_collapsed(value: str) -> str:
    return re.sub(r"(?<=[a-z])-(?=[a-z])", "", value)


def _bracket_inner(match: re.Match[str]) -> str:
    return (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()


def _is_valid_short_form(sf: str) -> bool:
    sf = sf.strip()
    if not sf or len(sf) < 2 or len(sf) > 18:
        return False
    if len(sf.split()) > 2:
        return False
    if any(ch in sf for ch in "()[]{};="):
        return False
    if not any(ch.isalpha() for ch in sf):
        return False
    if _DOSE_OR_STAT_RE.match(sf):
        return False
    low = sf.lower()
    if any(low.startswith(prefix) for prefix in _QUALIFIER_PREFIXES):
        return False
    if not any(ch.isupper() for ch in sf):
        return False
    if sf.isalpha() and sf[0].isupper() and sf[1:].islower():
        return False
    return True


def _is_brand_or_code_token(token: str) -> bool:
    """Single-token drug code or proprietary name (e.g., SPN-812, KarXT, CAPS-5, SF-36v2)."""
    token = token.strip()
    if not token or " " in token or len(token) < 3 or len(token) > 18:
        return False
    if any(ch in token for ch in "()[]{},;:=<>"):
        return False
    if _DOSE_OR_STAT_RE.match(token):
        return False
    low = token.lower()
    if any(low.startswith(prefix) for prefix in _QUALIFIER_PREFIXES):
        return False
    if any(ch.isupper() for ch in token) and any(ch.isdigit() for ch in token):
        return True
    if sum(1 for ch in token if ch.isupper()) >= 2:
        return True
    return False


def _is_clean_long_phrase(phrase: str) -> bool:
    phrase = phrase.strip()
    if not phrase or len(phrase) < 4 or len(phrase.split()) > 14:
        return False
    if ";" in phrase or "=" in phrase:
        return False
    if _STAT_PHRASE_RE.search(phrase):
        return False
    low = phrase.lower()
    if any(low.startswith(prefix) for prefix in _QUALIFIER_PREFIXES):
        return False
    if _DOSE_OR_STAT_RE.match(phrase):
        return False
    if not any(ch.isalpha() for ch in phrase):
        return False
    return True


def _word_initial_acronym_match(sf_try: str, words: list[str]) -> str | None:
    """Prefer exact word/subword-initial acronym alignment when available.

    Prevents classic backward-scan short-circuits on repeated letters, e.g.
    ``Schizophrenia spectrum disorders (SSD)`` returning ``spectrum disorders``.
    """
    if not sf_try.isalpha() or len(sf_try) < 2:
        return None
    # Flatten trailing words into (word_index, subword_text) preserving hyphenated subwords.
    max_words = min(len(words), len(sf_try) * 2 + 2)
    tail = words[-max_words:]
    subwords: list[tuple[int, str]] = []
    for idx, raw_w in enumerate(tail):
        clean_w = _fold_diacritics(raw_w).strip(" ,;:-–—\"'()[]{}")
        if not clean_w:
            continue
        for part in re.split(r"[-/]", clean_w):
            part_l = part.lower()
            if part_l:
                subwords.append((idx, part_l))

    if not subwords:
        return None

    # Match sf_try right-to-left against subword initial letters, allowing skipped connector words.
    s_idx = len(sf_try) - 1
    w_idx = len(subwords) - 1
    first_word_idx: int | None = None
    while s_idx >= 0 and w_idx >= 0:
        word_i, tok = subwords[w_idx]
        if tok[0] == sf_try[s_idx]:
            first_word_idx = word_i
            s_idx -= 1
            w_idx -= 1
        elif tok in _ABBR_CONNECTOR_WORDS and s_idx < len(sf_try) - 1:
            w_idx -= 1
        else:
            return None

    if s_idx < 0 and first_word_idx is not None:
        lf = " ".join(tail[first_word_idx:]).strip(" ,;:-–—")
        if len(lf) > len(sf_try):
            return lf
    return None


def _schwartz_hearst_match(short_form: str, left_context: str) -> str | None:
    """Schwartz-Hearst (PSB 2003) alignment with word-initial preference and diacritic folding."""
    sf_clean = re.sub(r"[^A-Za-z0-9]", "", _fold_diacritics(short_form))
    if len(sf_clean) < 2:
        return None
    sf_variants = [sf_clean.lower()]
    if sf_clean.endswith("s") and len(sf_clean) >= 3 and sf_clean[-2].isupper():
        sf_variants.append(sf_clean[:-1].lower())

    words = left_context.strip().split()
    if not words:
        return None

    for sf_try in sf_variants:
        wi = _word_initial_acronym_match(sf_try, words)
        if wi and short_form.lower() not in wi.lower().split():
            return wi

    max_words = min(len(words), min(len(sf_clean) + 5, len(sf_clean) * 2 + 2))
    window_raw = " ".join(words[-max_words:])
    window = _fold_diacritics(window_raw).lower()

    for sf_try in sf_variants:
        l_idx = len(window) - 1
        s_idx = len(sf_try) - 1
        while s_idx >= 0:
            ch = sf_try[s_idx]
            while l_idx >= 0 and window[l_idx] != ch:
                l_idx -= 1
            if l_idx < 0:
                break
            if s_idx == 0:
                while l_idx > 0 and window[l_idx - 1].isalnum():
                    l_idx -= 1
                if window[l_idx] != ch:
                    found = False
                    pos = l_idx - 1
                    while pos >= 0:
                        if window[pos] == ch and (pos == 0 or not window[pos - 1].isalnum()):
                            l_idx = pos
                            found = True
                            break
                        pos -= 1
                    if not found:
                        l_idx = -1
                        break
            else:
                l_idx -= 1
            s_idx -= 1
        if s_idx < 0 and l_idx >= 0:
            suffix_words = window[l_idx:].strip(" ,;:-–—").split()
            if suffix_words:
                lf = " ".join(words[-len(suffix_words):]).strip(" ,;:-–—")
                if len(lf) > len(short_form) and short_form.lower() not in lf.lower().split():
                    return lf
    return None


def extract_document_abbreviations(text: str) -> list[tuple[str, str]]:
    """Extract verified ``(long_form, short_form)`` pairs defined in ``text``."""
    if not text:
        return []
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def record_pair(long_form: str, short_form: str) -> None:
        lf = long_form.strip(" ,;:-–—")
        sf = short_form.strip(" ,;:-–—")
        if not lf or not sf:
            return
        key = (normalize_surface(lf), normalize_surface(sf))
        if key[0] == key[1] or key in seen:
            return
        seen.add(key)
        pairs.append((lf, sf))

    for match in _BRACKET_RE.finditer(text):
        inside = _bracket_inner(match)
        if not inside:
            continue
        inside_core = re.split(r"\s*[;,]\s*", inside, maxsplit=1)[0].strip()
        left_raw = text[max(0, match.start() - 180):match.start()]
        left = re.split(r"[.!?\n;:]", left_raw)[-1].strip()
        if not left:
            continue

        # 1. Standard Schwartz-Hearst: Long Form (SF) / Long Form [SF]
        if _is_valid_short_form(inside_core):
            lf = _schwartz_hearst_match(inside_core, left)
            if lf:
                record_pair(lf, inside_core)
                continue

        # 2. Reversed biomedical code definition: CODE (Long Name), e.g., SPN-812 (viloxazine extended-release)
        left_tokens = left.split()
        if left_tokens and _is_brand_or_code_token(left_tokens[-1]) and _is_clean_long_phrase(inside):
            if not _is_valid_short_form(inside):
                record_pair(inside, left_tokens[-1])
                continue

        # 3. Proprietary/code alias in brackets: Chemical/Scale Name (Code) / [Code]
        if _is_brand_or_code_token(inside_core):
            clause = re.split(r"\b(?:for|of|in|with|to|from|using|versus|vs\.?|or|and)\b", left)[-1].strip()
            if "," in clause and not re.search(r",\s*version\s+\d+\s*$", clause, re.IGNORECASE):
                clause = clause.split(",")[-1].strip()
            if _is_clean_long_phrase(clause):
                record_pair(clause, inside_core)

    return pairs


def _covers_full_left(long_form: str, left: str) -> bool:
    lf_norm = normalize_surface(long_form)
    left_norm = normalize_surface(left)
    if lf_norm == left_norm:
        return True
    tokens = left_norm.split()
    if len(tokens) > 1 and tokens[0] in ("the", "a", "an") and " ".join(tokens[1:]) == lf_norm:
        return True
    return False


def _is_ignorable_right_wrapper(label: str, right: str) -> bool:
    if not right:
        return True
    r_morph = normalize_morph(right)
    if label == "Assessment Scale":
        return r_morph in _SCALE_TRAILING_WRAPPERS
    if label == "Assessment Dimension":
        return r_morph in _DIMENSION_TRAILING_WRAPPERS
    if label in ("Medication", "Treatment"):
        return r_morph in _INTERVENTION_REDUNDANT_TAILS
    return False


def _decompose_entity_name(name: str, doc_text: str, label: str = "") -> tuple[list[str], set[str]]:
    """Return candidate surface forms derived from verified abbr/code syntax inside ``name``."""
    candidates: list[str] = [name]
    explicit_codes: set[str] = set()

    if ("(" in name and ")" in name) or ("[" in name and "]" in name):
        stripped_parts: list[str] = []
        last_end = 0
        any_stripped = False
        for match in _BRACKET_RE.finditer(name):
            inside = _bracket_inner(match)
            inside_core = re.split(r"\s*[;,]\s*", inside, maxsplit=1)[0].strip()
            left = name[:match.start()].strip()
            right = name[match.end():].strip()

            # Case 1: LF (SF) / LF [SF] via Schwartz-Hearst
            lf_match = _schwartz_hearst_match(inside_core, left) if _is_valid_short_form(inside_core) else None
            if lf_match:
                stripped_parts.append(name[last_end:match.start()])
                last_end = match.end()
                any_stripped = True
                if _is_ignorable_right_wrapper(label, right) and _covers_full_left(lf_match, left):
                    candidates.append(inside_core)
                    explicit_codes.add(normalize_surface(inside_core))
                continue

            # Case 2: Proprietary/code token in parens/brackets, e.g., (KarXT), [HDRS-17], [SF-36v2]
            if _is_brand_or_code_token(inside_core) and _is_clean_long_phrase(left):
                if (not doc_text) or (inside_core in doc_text) or (inside_core.lower() in doc_text.lower()):
                    stripped_parts.append(name[last_end:match.start()])
                    last_end = match.end()
                    any_stripped = True
                    if _is_ignorable_right_wrapper(label, right):
                        candidates.append(inside_core)
                        explicit_codes.add(normalize_surface(inside_core))
                    continue

            # Case 3: Reversed CODE (Long Form), e.g., SPN-812 (viloxazine extended-release)
            if _is_ignorable_right_wrapper(label, right) and _is_brand_or_code_token(left) and _is_clean_long_phrase(inside):
                candidates.append(left)
                candidates.append(inside)
                explicit_codes.add(normalize_surface(left))
                stripped_parts.append(name[last_end:match.end()])
                last_end = match.end()
                continue

            # Keep non-abbreviation clinical qualifiers (dose, subtype, criteria) verbatim.
            stripped_parts.append(name[last_end:match.end()])
            last_end = match.end()

        if any_stripped:
            stripped_parts.append(name[last_end:])
            cleaned = _SPACE_RE.sub(" ", "".join(stripped_parts)).strip(" ,")
            cleaned = re.sub(r"\s+-", "-", cleaned)
            if cleaned:
                candidates.append(cleaned)

    # Comma-appended abbreviation: "Treatment-resistant depression, TRD"
    comma_match = re.match(r"^(.+?),\s*([A-Za-z0-9-]{2,16})$", name.strip())
    if comma_match:
        left, right = comma_match.group(1).strip(), comma_match.group(2).strip()
        lf_match = _schwartz_hearst_match(right, left) if _is_valid_short_form(right) else None
        if lf_match:
            candidates.append(left)
            if _covers_full_left(lf_match, left):
                candidates.append(right)
                explicit_codes.add(normalize_surface(right))
        elif _is_brand_or_code_token(right) and _is_clean_long_phrase(left):
            candidates.extend([left, right])
            explicit_codes.add(normalize_surface(right))

    # Colon-prefixed code/brand: "KarXT: xanomeline-trospium chloride"
    colon_match = re.match(r"^([A-Za-z0-9-]{2,16})\s*:\s*(.+)$", name.strip())
    if colon_match:
        left, right = colon_match.group(1).strip(), colon_match.group(2).strip()
        if (_is_brand_or_code_token(left) or _is_valid_short_form(left)) and _is_clean_long_phrase(right):
            candidates.extend([left, right])
            explicit_codes.add(normalize_surface(left))

    return candidates, explicit_codes


def _type_scoped_wrapper_variants(label: str, text: str) -> list[str]:
    """Generate conservative type-bound wrapper-stripped variants without crossing labels."""
    morph = normalize_morph(text)
    if not morph:
        return []
    out: list[str] = []

    def _strip_suffixes(val: str, suffixes: tuple[str, ...], protected: tuple[str, ...] = ()) -> str:
        cur = val
        for _ in range(2):
            if any(cur.endswith(prot) for prot in protected):
                break
            changed = False
            for suf in suffixes:
                token_suf = " " + suf
                if cur.endswith(token_suf) and len(cur) > len(token_suf) + 2:
                    stem = normalize_morph(cur[: -len(token_suf)].strip(" ,;:-"))
                    if stem and len(stem) >= 3:
                        cur = stem
                        changed = True
                        break
            if not changed:
                break
        return cur

    if label == "Assessment Scale":
        stripped = _strip_suffixes(morph, _SCALE_TRAILING_WRAPPERS, protected=_SCALE_PROTECTED_TAILS)
        if stripped != morph:
            out.append(stripped)
        ver_clean = re.sub(r",\s*version\s+(\d+)\b", r" v\1", stripped)
        if ver_clean != stripped:
            out.append(ver_clean)

    elif label == "Assessment Dimension":
        stripped = _strip_suffixes(morph, _DIMENSION_TRAILING_WRAPPERS)
        if stripped != morph:
            out.append(stripped)

    elif label == "Symptom":
        cur = morph
        for pref in _SYMPTOM_LEADING_WRAPPERS:
            if cur.startswith(pref) and len(cur) > len(pref) + 2:
                cur = normalize_morph(cur[len(pref):])
                break
        cur = _strip_suffixes(cur, _SYMPTOM_TRAILING_WRAPPERS)
        if cur and cur != morph and len(cur) >= 3:
            out.append(cur)

    elif label == "Risk":
        stripped = _strip_suffixes(morph, _RISK_TRAILING_WRAPPERS)
        if stripped != morph:
            out.append(stripped)

    elif label in ("Medication", "Treatment"):
        tokens = morph.split()
        if len(tokens) >= 2 and tokens[-1] in _INTERVENTION_REDUNDANT_TAILS:
            stem = normalize_morph(" ".join(tokens[:-1]))
            if stem and stem not in _GENERIC_DRUG_CLASSES and (len(tokens) >= 3 or "(" in text or "[" in text):
                out.append(stem)

    return out


def _expand_phrase_abbreviations(text: str, doc_abbr_pairs: list[tuple[str, str]]) -> list[str]:
    if not doc_abbr_pairs:
        return []
    surf = normalize_surface(text)
    tokens = surf.split()
    if len(tokens) < 2:
        return []

    sf_to_lf: dict[str, str] = {}
    for lf, sf in doc_abbr_pairs:
        sf_norm = normalize_surface(sf)
        lf_norm = normalize_morph(lf)
        if (
            len(sf_norm) >= 2
            and " " not in sf_norm
            and sf_norm not in _PHRASE_ABBR_STOPWORDS
            and lf_norm
            and sf_norm not in lf_norm.split()
        ):
            sf_to_lf.setdefault(sf_norm, lf_norm)

    if not sf_to_lf:
        return []

    replaced = False
    expanded_tokens: list[str] = []
    for tok in tokens:
        if tok in sf_to_lf:
            expanded_tokens.append(sf_to_lf[tok])
            replaced = True
        elif "-" in tok:
            head, rest = tok.split("-", 1)
            if head in sf_to_lf and rest.isalpha():
                expanded_tokens.append(f"{sf_to_lf[head]}-{rest}")
                replaced = True
            else:
                expanded_tokens.append(tok)
        else:
            expanded_tokens.append(tok)

    if not replaced:
        return []
    return [normalize_morph(" ".join(expanded_tokens))]


def _parse_pharma_profile(text: str) -> dict[str, Any] | None:
    """Decompose a Medication or combination Treatment Plan name into active moieties & modifiers."""
    norm = normalize_morph(text)
    if not norm or "(" in norm or "[" in norm:
        return None
    if norm in _GENERIC_DRUG_CLASSES:
        return None

    route_groups: set[str] = set()
    release_groups: set[str] = set()
    had_non_contrast_modifier = False
    working = f" {norm} "

    for group_name, phrases in _PHARMA_RELEASE_GROUPS:
        for phr in sorted(phrases, key=len, reverse=True):
            pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
            if re.search(pat, working):
                release_groups.add(group_name)
                working = re.sub(pat, " ", working)

    for group_name, phrases in _PHARMA_ROUTE_GROUPS:
        for phr in sorted(phrases, key=len, reverse=True):
            pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
            if re.search(pat, working):
                route_groups.add(group_name)
                working = re.sub(pat, " ", working)

    for phr in sorted(_PHARMA_NON_CONTRAST_MODIFIERS, key=len, reverse=True):
        pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
        if re.search(pat, working):
            had_non_contrast_modifier = True
            working = re.sub(pat, " ", working)

    working = re.sub(
        r"\b(?:combination\s+(?:treatment|therapy|regimen)|combination)\b",
        " ",
        working,
    )
    working = _SPACE_RE.sub(" ", working).strip(" ,;:-+")
    if not working or working in _GENERIC_DRUG_CLASSES:
        return None

    raw_parts = re.split(
        r"\s*(?:\+|/|,?\s*administered\s+in\s+conjunction\s+with|\bin\s+conjunction\s+with\b|\bcombined\s+with\b|\band\b|\bwith\b)\s*",
        working,
    )

    moieties: list[str] = []
    any_salt_stripped = False
    for part in raw_parts:
        part = normalize_morph(part.strip(" ,;:-+"))
        if not part:
            continue
        part_tokens = [t for t in part.split() if t not in _PHARMA_SALTS]
        if len(part_tokens) != len(part.split()):
            any_salt_stripped = True
        cleaned_part = normalize_morph(" ".join(part_tokens))
        if not cleaned_part:
            continue
        if (
            " " not in cleaned_part
            and cleaned_part.count("-") == 1
            and all(seg.isalpha() and len(seg) >= 4 for seg in cleaned_part.split("-"))
            and cleaned_part.split("-")[0] not in _NON_DRUG_HYPHEN_PREFIXES
        ):
            sub_segs = [normalize_morph(seg) for seg in cleaned_part.split("-")]
            moieties.extend(sub_segs)
        else:
            moieties.append(cleaned_part)

    if not moieties:
        return None
    if len(moieties) == 1 and moieties[0] in _GENERIC_DRUG_CLASSES:
        return None

    canonical_moieties = tuple(sorted(dict.fromkeys(moieties)))
    return {
        "moieties": canonical_moieties,
        "route_groups": frozenset(route_groups),
        "release_groups": frozenset(release_groups),
        "had_salt": any_salt_stripped,
        "had_non_contrast_modifier": had_non_contrast_modifier,
        "is_combo": len(canonical_moieties) >= 2,
    }


def _compute_contrasting_moieties(
    all_nodes: Sequence[Mapping[str, Any]],
    doc_text: str,
) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    """Identify active moieties appearing with >=2 distinct routes or >=2 distinct release forms."""
    routes_by_moiety: dict[tuple[str, ...], set[str]] = {}
    releases_by_moiety: dict[tuple[str, ...], set[str]] = {}

    for node in all_nodes:
        label = str(node.get("label", "")).strip()
        if label != "Medication":
            continue
        name = str(node.get("name", "")).strip()
        cands, _ = _decompose_entity_name(name, doc_text, label=label)
        for cand in cands:
            prof = _parse_pharma_profile(cand)
            if not prof:
                continue
            m = prof["moieties"]
            if prof["route_groups"]:
                routes_by_moiety.setdefault(m, set()).update(prof["route_groups"])
            if prof["release_groups"]:
                releases_by_moiety.setdefault(m, set()).update(prof["release_groups"])

    route_conflicts = {m for m, gs in routes_by_moiety.items() if len(gs) >= 2}
    release_conflicts = {m for m, gs in releases_by_moiety.items() if len(gs) >= 2}
    return route_conflicts, release_conflicts


def _extract_prose_combo_aliases(
    primary_text: str,
    nodes: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    """Resolve document-anchored prose combination definitions for single-token Medication codes/brands.

    Example: ``KarXT combines xanomeline with the peripheral muscarinic receptor antagonist
    trospium chloride ...`` links ``KarXT`` to the multi-component moiety tuple
    ``('trospium', 'xanomeline')`` when that combination exists in the document's Medications,
    without ever merging ``KarXT`` with single-component ``xanomeline`` or ``trospium chloride``.
    """
    if not primary_text:
        return {}

    combo_moieties: set[tuple[str, ...]] = set()
    single_moieties: set[str] = set()
    candidate_aliases: list[str] = []

    for node in nodes:
        if str(node.get("label", "")).strip() != "Medication":
            continue
        name = str(node.get("name", "")).strip()
        if not name:
            continue
        cands, _ = _decompose_entity_name(name, primary_text, label="Medication")
        for cand in cands:
            prof = _parse_pharma_profile(cand)
            if not prof:
                continue
            m_tuple = prof["moieties"]
            if len(m_tuple) >= 2:
                combo_moieties.add(m_tuple)
            elif len(m_tuple) == 1:
                single_moieties.add(m_tuple[0])
        if " " not in name and "(" not in name and "[" not in name:
            surf = normalize_surface(name)
            if surf and surf not in _GENERIC_DRUG_CLASSES and not _DOSE_OR_STAT_RE.match(name):
                candidate_aliases.append(name)

    if not combo_moieties or not candidate_aliases:
        return {}

    resolved: dict[str, tuple[str, ...]] = {}
    seen_aliases: set[str] = set()
    for alias in candidate_aliases:
        alias_norm = normalize_surface(alias)
        if alias_norm in seen_aliases:
            continue
        seen_aliases.add(alias_norm)

        # Skip names that already decompose into a known multi-component moiety tuple.
        own_prof = _parse_pharma_profile(alias)
        if own_prof and len(own_prof["moieties"]) >= 2:
            continue

        pat = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(alias)}"
            rf"(?:\s*,\s*(?:a\s+)?(?:fixed[- ]dose\s+)?(?:oral\s+|intranasal\s+)?combination\s+of|"
            rf"\s+(?:combines|is\s+(?:a\s+)?(?:fixed[- ]dose\s+)?combination\s+of|is\s+composed\s+of|consists\s+of|comprises|co-formulates))"
            rf"\s+([^.;\n]{{4,260}})",
            re.IGNORECASE,
        )
        matched_tuples: set[tuple[str, ...]] = set()
        for m in pat.finditer(primary_text):
            clause = m.group(1)
            stop = _PROSE_COMBO_STOP_CLAUSE_RE.search(clause)
            if stop:
                clause = clause[:stop.start()]
            clause_norm = normalize_surface(clause)
            if not clause_norm:
                continue

            for m_tuple in combo_moieties:
                positions: list[tuple[int, int]] = []
                all_present = True
                for comp in m_tuple:
                    hit = re.search(rf"(?<![a-z0-9]){re.escape(comp)}(?![a-z0-9])", clause_norm)
                    if not hit:
                        all_present = False
                        break
                    positions.append((hit.start(), hit.end()))
                if not all_present:
                    continue

                # Require explicit combination connector ("and"/"with"/"+"/"/") between adjacent components.
                positions.sort()
                connectors_ok = True
                for (_, prev_end), (next_start, _) in zip(positions, positions[1:]):
                    between = clause_norm[prev_end:next_start]
                    if not re.search(r"(?:\band\b|\bwith\b|\+|/)", between):
                        connectors_ok = False
                        break
                if not connectors_ok:
                    continue

                # Reject if another distinct single-drug moiety from this document also appears in the clause.
                extra_drug = any(
                    other not in m_tuple
                    and other != alias_norm
                    and re.search(rf"(?<![a-z0-9]){re.escape(other)}(?![a-z0-9])", clause_norm)
                    for other in single_moieties
                )
                if extra_drug:
                    continue
                matched_tuples.add(m_tuple)

        if len(matched_tuples) == 1:
            resolved[alias_norm] = next(iter(matched_tuples))

    return resolved


def _extract_version_signature(name: str) -> tuple[frozenset[str], frozenset[str]]:
    norm = normalize_surface(name)
    nums = frozenset(_NUMERIC_TOKEN_RE.findall(norm))
    romans = frozenset(_ROMAN_VERSION_RE.findall(norm))
    return nums, romans


@dataclass(frozen=True)
class EntitySignature:
    label: str
    raw_name: str
    exact_key: str
    primary_keys: frozenset[str]
    alias_keys: frozenset[str]
    explicit_codes: frozenset[str]
    version_sig: tuple[frozenset[str], frozenset[str]]
    pharma_tagged_moieties: frozenset[tuple[str, str]]  # (moiety_base, tag_signature)


def _build_entity_signature(
    node: Mapping[str, Any],
    primary_text: str,
    doc_abbr_pairs: list[tuple[str, str]],
    *,
    route_conflicts: set[tuple[str, ...]],
    release_conflicts: set[tuple[str, ...]],
    prose_combo_aliases: dict[str, tuple[str, ...]],
) -> EntitySignature:
    label = str(node["label"]).strip()
    name = str(node["name"]).strip()
    exact_key = normalize_basic(name)

    raw_candidates, explicit_codes = _decompose_entity_name(name, primary_text, label=label)

    primary_keys: set[str] = set()
    secondary_keys: set[str] = set()
    pharma_tagged_moieties: set[tuple[str, str]] = set()

    def add_variants(text_val: str, target_set: set[str]) -> None:
        surf = normalize_surface(text_val)
        morph = normalize_morph(text_val)
        if surf:
            target_set.add(surf)
            target_set.add(_hyphen_collapsed(surf))
        if morph:
            target_set.add(morph)
            target_set.add(_hyphen_collapsed(morph))

    for cand in raw_candidates:
        add_variants(cand, primary_keys)

    # Expand whole-entity verified (LF, SF) pairs at primary level.
    for lf, sf in doc_abbr_pairs:
        lf_forms = {normalize_surface(lf), normalize_morph(lf), _hyphen_collapsed(normalize_morph(lf))}
        sf_forms = {normalize_surface(sf), normalize_morph(sf)}
        if primary_keys & lf_forms:
            primary_keys |= sf_forms
        if primary_keys & sf_forms:
            primary_keys |= lf_forms

    # Phrase-internal verified abbreviation expansion (e.g., "concentrated ERP").
    for cand in list(raw_candidates):
        for expanded in _expand_phrase_abbreviations(cand, doc_abbr_pairs):
            add_variants(expanded, secondary_keys)

    # Type-scoped controlled wrapper stripping.
    seed_for_wrappers = list(raw_candidates) + list(primary_keys) + list(secondary_keys)
    for cand in seed_for_wrappers:
        for stripped in _type_scoped_wrapper_variants(label, cand):
            add_variants(stripped, secondary_keys)

    # Re-link document abbreviations after wrapper stripping.
    all_so_far = primary_keys | secondary_keys
    for lf, sf in doc_abbr_pairs:
        lf_forms = {normalize_surface(lf), normalize_morph(lf), _hyphen_collapsed(normalize_morph(lf))}
        sf_forms = {normalize_surface(sf), normalize_morph(sf)}
        if all_so_far & lf_forms:
            secondary_keys |= sf_forms
        if all_so_far & sf_forms:
            secondary_keys |= lf_forms

    # Pharmaceutical active-moiety / salt / dosage-form & combination alignment.
    if label in ("Medication", "Treatment Plan"):
        pharma_seeds = list(raw_candidates) + [
            k for k in (primary_keys | secondary_keys) if "(" not in k and "[" not in k
        ]
        for cand in pharma_seeds:
            prof = _parse_pharma_profile(cand)
            if not prof:
                continue
            m_tuple = prof["moieties"]
            m_base = "+".join(m_tuple)
            if label == "Treatment Plan":
                if prof["is_combo"]:
                    secondary_keys.add(f"__combo__:{m_base}")
            else:
                kept_tags: list[str] = []
                if m_tuple in route_conflicts and prof["route_groups"]:
                    kept_tags.extend(f"route={g}" for g in sorted(prof["route_groups"]))
                if m_tuple in release_conflicts and prof["release_groups"]:
                    kept_tags.extend(f"rel={g}" for g in sorted(prof["release_groups"]))
                if kept_tags:
                    tag_str = "&".join(kept_tags)
                    secondary_keys.add(f"__moiety__:{m_base}|{tag_str}")
                    pharma_tagged_moieties.add((m_base, tag_str))
                else:
                    secondary_keys.add(f"__moiety__:{m_base}")

        if label == "Medication" and prose_combo_aliases:
            for key in (normalize_surface(name), *list(primary_keys)):
                if key in prose_combo_aliases:
                    m_tuple = prose_combo_aliases[key]
                    m_base = "+".join(m_tuple)
                    if m_tuple not in route_conflicts and m_tuple not in release_conflicts:
                        secondary_keys.add(f"__moiety__:{m_base}")

    all_keys = primary_keys | secondary_keys

    primary_for_version = (
        raw_candidates[-1]
        if len(raw_candidates) > 1 and "(" not in raw_candidates[-1] and "[" not in raw_candidates[-1]
        else name
    )
    return EntitySignature(
        label=label,
        raw_name=name,
        exact_key=exact_key,
        primary_keys=frozenset(primary_keys),
        alias_keys=frozenset(all_keys),
        explicit_codes=frozenset(explicit_codes),
        version_sig=_extract_version_signature(primary_for_version),
        pharma_tagged_moieties=frozenset(pharma_tagged_moieties),
    )


def _has_hard_conflict(a: EntitySignature, b: EntitySignature) -> bool:
    """Return True when two entities must NEVER belong to the same coreference cluster."""
    if a.label != b.label:
        return True
    if a.explicit_codes and b.explicit_codes and not (a.explicit_codes & b.explicit_codes):
        return True
    if a.version_sig[0] and b.version_sig[0] and a.version_sig[0] != b.version_sig[0]:
        return True
    if a.version_sig[1] and b.version_sig[1] and a.version_sig[1] != b.version_sig[1]:
        return True
    if (a.version_sig[0] and b.version_sig[1] and not a.version_sig[1] and not b.version_sig[0]) or (
        a.version_sig[1] and b.version_sig[0] and not a.version_sig[0] and not b.version_sig[1]
    ):
        return True
    # Contrasting route/release tags on the same active moiety must never merge.
    if a.pharma_tagged_moieties and b.pharma_tagged_moieties:
        for m_a, tag_a in a.pharma_tagged_moieties:
            for m_b, tag_b in b.pharma_tagged_moieties:
                if m_a == m_b and tag_a != tag_b:
                    return True
    return False


def _entity_pair_weight(a: EntitySignature, b: EntitySignature) -> int:
    if a.label != b.label:
        return 0
    if a.exact_key == b.exact_key:
        return 100
    if _has_hard_conflict(a, b):
        return 0
    if a.primary_keys & b.primary_keys:
        return 20
    if a.alias_keys & b.alias_keys:
        return 10
    return 0


def _cluster_signatures(sigs: list[EntitySignature]) -> list[list[int]]:
    """Deterministic conflict-checked agglomerative clustering within each entity label."""
    n = len(sigs)
    if n <= 1:
        return [[i] for i in range(n)]

    edges: list[tuple[int, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            w = _entity_pair_weight(sigs[i], sigs[j])
            if w > 0:
                edges.append((-w, i, j))
    edges.sort()

    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        ci, cj = members[ri], members[rj]
        if any(_has_hard_conflict(sigs[u], sigs[v]) for u in ci for v in cj):
            continue
        if ri > rj:
            ri, rj = rj, ri
            ci, cj = cj, ci
        parent[rj] = ri
        members[ri] = sorted(ci + cj)
        del members[rj]

    return [members[root] for root in sorted(members)]


# ---------------------------------------------------------------------------
# Step 3: Canonical representative selection & lossless provenance merging
# ---------------------------------------------------------------------------

def _earliest_body_start(entity: Mapping[str, Any]) -> int | None:
    starts = [
        a["start"]
        for a in (entity.get("mentions") or [])
        if isinstance(a, Mapping)
        and a.get("context", "body") == "body"
        and isinstance(a.get("start"), int)
    ]
    return min(starts) if starts else None


def _has_redundant_wrapper(label: str, name: str) -> bool:
    morph = normalize_morph(name)
    if not morph:
        return False
    if label == "Assessment Scale":
        if any(morph.endswith(prot) for prot in _SCALE_PROTECTED_TAILS):
            return False
        return any(morph.endswith(" " + suf) for suf in _SCALE_TRAILING_WRAPPERS)
    if label == "Assessment Dimension":
        return any(morph.endswith(" " + suf) for suf in _DIMENSION_TRAILING_WRAPPERS)
    if label == "Symptom":
        if any(morph.startswith(pref) for pref in _SYMPTOM_LEADING_WRAPPERS):
            return True
        return any(morph.endswith(" " + suf) for suf in ("symptom severity", "severity"))
    if label in ("Medication", "Treatment"):
        tokens = morph.split()
        if len(tokens) >= 2 and tokens[-1] in _INTERVENTION_REDUNDANT_TAILS:
            stem = normalize_morph(" ".join(tokens[:-1]))
            if stem and stem not in _GENERIC_DRUG_CLASSES and (len(tokens) >= 3 or "(" in name or "[" in name):
                return True
    return False


def _has_trial_regimen_modifier(label: str, name: str) -> bool:
    if label != "Medication":
        return False
    prof = _parse_pharma_profile(name)
    return bool(prof and prof.get("had_non_contrast_modifier"))


def _representative_rank(
    idx: int,
    entity: Mapping[str, Any],
    doc_short_forms: set[str],
    prose_combo_aliases: dict[str, tuple[str, ...]],
    doc_abbr_pairs: list[tuple[str, str]],
) -> tuple[Any, ...]:
    """Ranking tuple for selecting the canonical representative within a cluster (higher is better)."""
    label = str(entity.get("label", "")).strip()
    name = str(entity.get("name", "")).strip()
    surf = normalize_surface(name)
    morph = normalize_morph(name)

    grounded = int(entity.get("grounding_verified", True) is True)
    src = entity.get("canonical_name_source")
    src_rank = 2 if src in (None, "copied") else (1 if src == "input_title" else 0)

    is_bare_short = (
        surf in doc_short_forms
        or surf in prose_combo_aliases
        or (
            " " not in name
            and "(" not in name
            and "[" not in name
            and (_is_valid_short_form(name) or _is_brand_or_code_token(name))
        )
    )
    has_unexpanded_abbr = bool(_expand_phrase_abbreviations(name, doc_abbr_pairs))
    no_wrapper = int(not _has_redundant_wrapper(label, name))
    no_regimen_noise = int(not _has_trial_regimen_modifier(label, name))

    morph_words = len(morph.split())
    morph_len = len(morph)
    earliest = _earliest_body_start(entity)
    earliest_key = -(earliest if earliest is not None else 10**9)

    return (
        grounded,
        src_rank,
        int(not is_bare_short),
        int(not has_unexpanded_abbr),
        no_regimen_noise,
        no_wrapper,
        morph_words,
        morph_len,
        earliest_key,
        -idx,
    )


def _merge_cluster_entities(
    cluster_indices: list[int],
    entities: Sequence[Mapping[str, Any]],
    doc_short_forms: set[str],
    prose_combo_aliases: dict[str, tuple[str, ...]],
    doc_abbr_pairs: list[tuple[str, str]],
) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    """Merge a same-label coreference cluster into one representative with lossless provenance."""
    best_idx = max(
        cluster_indices,
        key=lambda i: _representative_rank(i, entities[i], doc_short_forms, prose_combo_aliases, doc_abbr_pairs),
    )
    rep = deepcopy(dict(entities[best_idx]))
    others = [entities[i] for i in cluster_indices if i != best_idx]
    if not others:
        return rep, []

    all_members = [entities[best_idx], *others]

    # Merge list-valued provenance fields losslessly with deduplication.
    for list_field in ("mentions", "canonical_name_anchors", "source_windows"):
        if any(isinstance(m.get(list_field), list) for m in all_members):
            merged_list: list[Any] = []
            for m in all_members:
                for item in (m.get(list_field) or []):
                    item_copy = deepcopy(item)
                    if item_copy not in merged_list:
                        merged_list.append(item_copy)
            if list_field in ("mentions", "canonical_name_anchors"):
                merged_list.sort(
                    key=lambda a: (
                        a.get("context", "body") != "body",
                        a.get("start", -1),
                        a.get("end", -1),
                    )
                    if isinstance(a, Mapping)
                    else (True, -1, -1)
                )
            rep[list_field] = merged_list

    if any(isinstance(m.get("source_lines"), list) for m in all_members):
        lines: list[Any] = []
        for m in all_members:
            for line_no in (m.get("source_lines") or []):
                if line_no not in lines:
                    lines.append(line_no)
        rep["source_lines"] = lines

    if any(isinstance(m.get("rule_rejections"), list) for m in all_members):
        rejections: list[Any] = []
        for m in all_members:
            for rej in (m.get("rule_rejections") or []):
                rej_copy = deepcopy(rej)
                if rej_copy not in rejections:
                    rejections.append(rej_copy)
        rep["rule_rejections"] = rejections

    if any("grounding_verified" in m for m in all_members):
        rep["grounding_verified"] = any(bool(m.get("grounding_verified")) for m in all_members)

    if any("canonical_name_source" in m for m in all_members):
        sources = [m.get("canonical_name_source") for m in all_members]
        if "copied" in sources:
            rep["canonical_name_source"] = "copied"
        elif "input_title" in sources:
            rep["canonical_name_source"] = "input_title"
        elif rep.get("canonical_name_source") is None:
            rep["canonical_name_source"] = next((s for s in sources if s is not None), "model_inferred")

    return rep, others


def _order_canonical_entities(
    entities_with_min_idx: list[tuple[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Order canonicalized entities stably by earliest body source position."""
    has_any_body_mention = any(
        _earliest_body_start(ent) is not None for _, ent in entities_with_min_idx
    )
    if not has_any_body_mention:
        return [ent for _, ent in sorted(entities_with_min_idx, key=lambda row: row[0])]

    def sort_key(row: tuple[int, dict[str, Any]]) -> tuple[int, str, str]:
        _, ent = row
        earliest = _earliest_body_start(ent)
        return (
            earliest if earliest is not None else -1,
            str(ent.get("label", "")),
            normalize_basic(str(ent.get("name", ""))),
        )

    return [ent for _, ent in sorted(entities_with_min_idx, key=sort_key)]


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------

def canonicalize_document_entities(
    text: str,
    entities: Sequence[Mapping[str, Any]],
    *,
    filter_secondary_language: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Canonicalize and deduplicate Stage 1 entities within a single document.

    Steps:
    1. Filter entities grounded exclusively inside appended secondary-language
       translated sections (when ``filter_secondary_language=True``).
    2. Build same-label coreference clusters using document-anchored
       abbreviations/codes, surface/morphological normalization, type-scoped
       wrapper stripping, prose combination definitions, and RxNorm-aligned
       active-moiety matching with strict clinical safety guardrails.
    3. Pick one grounded canonical representative per cluster and merge all
       provenance (``mentions``, ``canonical_name_anchors``, ``source_windows``,
       ``source_lines``, ``grounding_verified``) losslessly.
    """
    input_entities = [deepcopy(dict(e)) for e in entities]
    before_count = len(input_entities)

    secondary_spans = detect_secondary_language_spans(text) if filter_secondary_language else []
    kept_entities: list[dict[str, Any]] = []
    filtered_secondary: list[dict[str, Any]] = []

    for ent in input_entities:
        if secondary_spans and _is_secondary_language_only_entity(ent, text, secondary_spans):
            filtered_secondary.append(ent)
        else:
            kept_entities.append(ent)

    primary_text = _mask_secondary_spans(text, secondary_spans) if secondary_spans else text
    doc_abbr_pairs = extract_document_abbreviations(primary_text)
    doc_short_forms = {normalize_surface(sf) for _, sf in doc_abbr_pairs}
    route_conflicts, release_conflicts = _compute_contrasting_moieties(kept_entities, primary_text)
    prose_combo_aliases = _extract_prose_combo_aliases(primary_text, kept_entities)

    sigs = [
        _build_entity_signature(
            ent,
            primary_text,
            doc_abbr_pairs,
            route_conflicts=route_conflicts,
            release_conflicts=release_conflicts,
            prose_combo_aliases=prose_combo_aliases,
        )
        for ent in kept_entities
    ]

    clusters = _cluster_signatures(sigs)

    merged_with_idx: list[tuple[int, dict[str, Any]]] = []
    merged_clusters_report: list[dict[str, Any]] = []
    merged_entity_count = 0

    for cluster_indices in clusters:
        rep, others = _merge_cluster_entities(
            cluster_indices,
            kept_entities,
            doc_short_forms,
            prose_combo_aliases,
            doc_abbr_pairs,
        )
        merged_with_idx.append((min(cluster_indices), rep))
        if others:
            merged_entity_count += len(others)
            merged_clusters_report.append({
                "label": rep["label"],
                "canonical_id": rep.get("id"),
                "canonical_name": rep["name"],
                "merged_aliases": [str(m["name"]) for m in others],
                "merged_ids": [m.get("id") for m in others],
            })

    canonical_entities = _order_canonical_entities(merged_with_idx)
    report: dict[str, Any] = {
        "applied": True,
        "filter_secondary_language": bool(filter_secondary_language),
        "before_count": before_count,
        "after_count": len(canonical_entities),
        "merged_entity_count": merged_entity_count,
        "filtered_secondary_language_count": len(filtered_secondary),
        "secondary_language_spans": secondary_spans,
        "filtered_secondary_language_entities": [
            {"id": e.get("id"), "label": e.get("label"), "name": e.get("name")}
            for e in filtered_secondary
        ],
        "merged_clusters": merged_clusters_report,
        "doc_abbreviations": [[lf, sf] for lf, sf in doc_abbr_pairs],
        "prose_combo_aliases": [
            {"alias": alias, "moieties": list(moieties)}
            for alias, moieties in sorted(prose_combo_aliases.items())
        ],
    }
    return canonical_entities, report


def canonicalize_entity_result(
    text: str,
    entity_result: Mapping[str, Any],
    *,
    filter_secondary_language: bool = True,
) -> dict[str, Any]:
    """Return a new entity-stage result with Stage 1.5 applied to ``filtered_entities``.

    Never mutates ``entity_result`` in place and preserves original ``entities`` /
    ``raw_entities`` untouched for auditability.
    """
    result = deepcopy(dict(entity_result))
    trace = result.setdefault("trace", {})

    if not result.get("valid"):
        before_n = len(result.get("filtered_entities") or [])
        trace["canonicalization"] = {
            "applied": False,
            "reason": "invalid_entity_result",
            "filter_secondary_language": bool(filter_secondary_language),
            "before_count": before_n,
            "after_count": before_n,
            "merged_entity_count": 0,
            "filtered_secondary_language_count": 0,
            "secondary_language_spans": [],
            "filtered_secondary_language_entities": [],
            "merged_clusters": [],
            "doc_abbreviations": [],
            "prose_combo_aliases": [],
        }
        return result

    canonical_filtered, report = canonicalize_document_entities(
        text,
        result.get("filtered_entities") or [],
        filter_secondary_language=filter_secondary_language,
    )
    result["filtered_entities"] = canonical_filtered
    if "validated_entities" in result:
        result["validated_entities"] = deepcopy(canonical_filtered)
    trace["filtered_entities"] = len(canonical_filtered)
    trace["canonicalization"] = report
    return result
