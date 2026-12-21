"""Deterministic entity alignment (L2) and ontology-closure alignment (L3).

Pure Python standard-library implementation designed to run alongside strict
``graph`` scoring without modifying strict metrics or relying on external LLMs.

- **L2 (``graph_aligned``)**: Document-anchored abbreviation extraction
  (Schwartz-Hearst + verified biomedical code aliases across ``(...)`` and
  ``[...]``, including phrase-internal token expansion), conservative English
  morphological and slash/plus normalization, type-scoped metric/wrapper suffix
  stripping, document-uniqueness-guarded pharmaceutical active-moiety / salt /
  dosage-form coreference, combination regimen normalization, explicit/external
  alias clusters, and exact 1-to-1 maximum-weight bipartite matching (Hungarian
  algorithm) within each entity type.
- **L3 (``graph_closure``)**: Declarative, reversible schema-level logical
  equivalence applied on top of L2-aligned entities: symmetric relation
  canonicalization, unconditional and endpoint-typed inverse normalization,
  safe property chains (``has_subsymptom``, scale-symptom-disease,
  scale-dimension-disease, upward disease-subtype symptom/scale inheritance),
  and symmetric cross-granularity bridge / triangle redundancy folding.
  Medically unsafe inferences (such as blurring ``investigational_treatment_for``
  with ``therapeutically_indicated_for`` on diseases, propagating compound
  therapy indications to auxiliary ingredients, or crossing entity types) are
  explicitly excluded.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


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

# Suffixes that end in "s" in their singular medical/English form.
_NON_PLURAL_SUFFIXES = (
    "ss", "us", "is", "osis", "asis", "itis", "ics", "news", "series",
    "species", "lens", "status", "dosage", "plus", "minus", "versus",
)

# Matches both round parentheses (...) and square brackets [...].
_BRACKET_RE = re.compile(r"\(([^()]+)\)|\[([^\[\]]+)\]")
_DASH_RE = re.compile(r"[‐‑‒–—−]")
_SPACE_RE = re.compile(r"\s+")
_NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ROMAN_VERSION_RE = re.compile(r"\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\b", re.IGNORECASE)

# Type-scoped trailing wrapper phrases (ordered longest-first).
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

# Controlled pharmaceutical vocabularies (RxNorm IN / PIN / SCDF layers).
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

# Generic drug classes that must never lose route/class qualifiers (e.g., "oral antidepressant").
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


@dataclass(frozen=True)
class OntologyClosureRules:
    """Declarative OWL-style schema equivalence and property-chain rules for L3 scoring.

    The defaults follow MedicalNER schemas v3.1.0 (schema1026.xlsx) and v3.2.0
    (schema1115.xlsx), strictly excluding clinically unsafe propagations.
    Every rule tuple is self-contained: removing an entry from any tuple below
    cleanly disables that rule without modifying closure engine code.
    """

    # 1. Symmetric undirected relations: (A, r, B) <-> (B, r, A)
    symmetric_relations: frozenset[str] = frozenset({
        "co_occurs_with",
        "combined_with",
        "differentiates_from",
        "interacts_with",
    })

    # 2. Unconditional exact inverse relations: (A, inv_rel, B) -> (B, canonical_rel, A)
    inverse_relations: tuple[tuple[str, str], ...] = (
        ("follows", "precedes"),
        ("contraindicated_for", "contraindicated_in"),
        ("recommended_by", "based_on"),
    )

    # 3. Endpoint-typed edge rewrites (REVERSIBLE: delete tuples below to disable).
    # Format: (allowed_source_types, relation, allowed_target_types, canonical_relation, reverse_endpoints)
    # Maps Intervention --[therapeutically_indicated_for | investigational_treatment_for]--> Symptom
    # onto Symptom --[relieved_by]--> Intervention.
    # Disease targets are NOT included, keeping investigational_treatment_for -> Disease and
    # therapeutically_indicated_for -> Disease strictly distinct.
    typed_edge_rewrites: tuple[tuple[frozenset[str], str, frozenset[str], str, bool], ...] = (
        # --- BEGIN REVERSIBLE SYMPTOM-RELIEF EQUIVALENCE (delete these 2 tuples to disable) ---
        (
            frozenset({"Medication", "Treatment", "Treatment Plan"}),
            "therapeutically_indicated_for",
            frozenset({"Symptom"}),
            "relieved_by",
            True,
        ),
        (
            frozenset({"Medication", "Treatment", "Treatment Plan"}),
            "investigational_treatment_for",
            frozenset({"Symptom"}),
            "relieved_by",
            True,
        ),
        # --- END REVERSIBLE SYMPTOM-RELIEF EQUIVALENCE ---
    )

    # 4. Transitive relations: (A, r, B) & (B, r, C) -> (A, r, C)
    transitive_relations: frozenset[str] = frozenset({
        "has_subsymptom",
        "subtype_of",
    })

    # 5. Shared-source chains: (X, r1, S) & (X, r2, D) -> (S, r_out, D)
    # Encodes r1^-1 o r2 <= r_out (e.g., has_subsymptom^-1 o is_symptom_of <= is_symptom_of).
    shared_source_chains: tuple[tuple[str, str, str], ...] = (
        ("has_subsymptom", "is_symptom_of", "is_symptom_of"),
    )

    # 6. Sequential chains: (U, r1, M) & (M, r2, V) -> (U, r_out, V)
    # Encodes r1 o r2 <= r_out.
    sequential_chains: tuple[tuple[str, str, str], ...] = (
        ("presents_with", "has_subsymptom", "presents_with"),
        # Scale evaluates Symptom + Symptom is_symptom_of Disease => Scale evaluates Disease
        ("evaluates", "is_symptom_of", "evaluates"),
        # Scale measures Assessment Dimension + Dimension associated_with Disease => Scale evaluates Disease
        ("measures", "associated_with", "evaluates"),
        # Upward Disease-subtype inheritance for symptoms and scales ONLY (never treatment indications!):
        ("is_symptom_of", "subtype_of", "is_symptom_of"),
        ("evaluates", "subtype_of", "evaluates"),
    )

    # 7. Symptom-relief triangle redundancy rules (REVERSIBLE: delete tuple below to disable).
    # Format: (symptom_relief_rel, symptom_to_disease_rel, intervention_to_disease_rels)
    # When both sides agree on an intervention-to-disease edge (M, r_ind, D) and S is_symptom_of D,
    # an extra (S, relieved_by, M) edge on only one side is folded as a redundant symptom-level facet.
    symptom_relief_triangles: tuple[tuple[str, str, frozenset[str]], ...] = (
        # --- BEGIN REVERSIBLE SYMPTOM-RELIEF TRIANGLE RULE (delete this tuple to disable) ---
        (
            "relieved_by",
            "is_symptom_of",
            frozenset({"therapeutically_indicated_for", "investigational_treatment_for"}),
        ),
        # --- END REVERSIBLE SYMPTOM-RELIEF TRIANGLE RULE ---
    )


DEFAULT_CLOSURE_RULES = OntologyClosureRules()


def normalize_basic(value: str) -> str:
    """Strict baseline normalization identical to ``evaluate._name``."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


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
    """Conservative singularization for trailing English biomedical nouns."""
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
    """Conservative morphological normalization (leading article + trailing plural)."""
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
    """Normalize hyphenated compounds such as post-traumatic <-> posttraumatic."""
    return re.sub(r"(?<=[a-z])-(?=[a-z])", "", value)


def _bracket_inner(match: re.Match[str]) -> str:
    return (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()


def _is_valid_short_form(sf: str) -> bool:
    sf = sf.strip()
    if not sf or len(sf) < 2 or len(sf) > 18:
        return False
    if len(sf.split()) > 2:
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
    low = phrase.lower()
    if any(low.startswith(prefix) for prefix in _QUALIFIER_PREFIXES):
        return False
    if _DOSE_OR_STAT_RE.match(phrase):
        return False
    if not any(ch.isalpha() for ch in phrase):
        return False
    return True


def _schwartz_hearst_match(short_form: str, left_context: str) -> str | None:
    """Classic Schwartz-Hearst (PSB 2003) backward alignment with diacritic folding."""
    sf_clean = re.sub(r"[^A-Za-z0-9]", "", _fold_diacritics(short_form))
    if len(sf_clean) < 2:
        return None
    sf_variants = [sf_clean.lower()]
    if sf_clean.endswith("s") and len(sf_clean) >= 3 and sf_clean[-2].isupper():
        sf_variants.append(sf_clean[:-1].lower())

    words = left_context.strip().split()
    if not words:
        return None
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
    """Extract verified ``(long_form, short_form)`` pairs defined in ``text``.

    Supports both ``(...)`` and ``[...]`` definitions plus conservative biomedical
    code/proprietary alias detection anchored in the same source document.
    Non-abbreviation clinical qualifiers (doses, age/population modifiers,
    subtypes like ``(loss of consciousness)``) are excluded.
    """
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

        # 3. Proprietary/code alias in brackets: Chemical/Scale Name (Code) / [Code],
        #    e.g., xanomeline-trospium chloride (KarXT), 17-item Hamilton Depression Rating Scale [HDRS-17]
        if _is_brand_or_code_token(inside_core):
            clause = re.split(r"\b(?:for|of|in|with|to|from|using|versus|vs\.?|or|and)\b", left)[-1].strip()
            # Keep versioned comma clauses like "Survey, version 2" intact while splitting list commas.
            if "," in clause and not re.search(r",\s*version\s+\d+\s*$", clause, re.IGNORECASE):
                clause = clause.split(",")[-1].strip()
            if _is_clean_long_phrase(clause):
                record_pair(clause, inside_core)

    return pairs


def _covers_full_left(long_form: str, left: str) -> bool:
    """Return True if ``long_form`` spans all of ``left`` (ignoring leading article)."""
    lf_norm = normalize_surface(long_form)
    left_norm = normalize_surface(left)
    if lf_norm == left_norm:
        return True
    tokens = left_norm.split()
    if len(tokens) > 1 and tokens[0] in ("the", "a", "an") and " ".join(tokens[1:]) == lf_norm:
        return True
    return False


def _is_ignorable_right_wrapper(label: str, right: str) -> bool:
    """Return True when trailing text after ``(ABBR)`` is purely a redundant type wrapper."""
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
    """Return candidate surface strings derived from verified abbr/code syntax inside ``name``.

    Also returns any explicit short-form codes attached to the full entity so
    distinct versioned entities (e.g., CAPS-5 vs CAPS-IV) never merge.
    """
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

            # Otherwise keep the bracketed text verbatim (clinical qualifier, dose, subtype).
            stripped_parts.append(name[last_end:match.end()])
            last_end = match.end()

        if any_stripped:
            stripped_parts.append(name[last_end:])
            cleaned = _SPACE_RE.sub(" ", "".join(stripped_parts)).strip(" ,")
            cleaned = re.sub(r"\s+-", "-", cleaned)
            if cleaned:
                candidates.append(cleaned)

    # Handle comma-appended abbreviation: "Treatment-resistant depression, TRD"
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

    # Handle colon-prefixed code/brand: "KarXT: xanomeline-trospium chloride"
    colon_match = re.match(r"^([A-Za-z0-9-]{2,16})\s*:\s*(.+)$", name.strip())
    if colon_match:
        left, right = colon_match.group(1).strip(), colon_match.group(2).strip()
        if (_is_brand_or_code_token(left) or _is_valid_short_form(left)) and _is_clean_long_phrase(right):
            candidates.extend([left, right])
            explicit_codes.add(normalize_surface(left))

    return candidates, explicit_codes


def _type_scoped_wrapper_variants(label: str, text: str) -> list[str]:
    """Generate conservative type-bound wrapper-stripped variants without crossing entity types."""
    morph = normalize_morph(text)
    if not morph:
        return []
    out: list[str] = []

    def _strip_suffixes(val: str, suffixes: tuple[str, ...], protected: tuple[str, ...] = ()) -> str:
        cur = val
        for _ in range(2):
            if any(cur.endswith(p) for p in protected):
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
        # Also handle version clause left before [SF-36v2], e.g. "36-item short form survey, version 2"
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
            # Strip trailing generic class word when preceded by an acronym/specific multi-word phrase
            # (e.g., "second-generation antipsychotic (SGA) medication", "concentrated ERP treatment").
            stem = normalize_morph(" ".join(tokens[:-1]))
            if stem and stem not in _GENERIC_DRUG_CLASSES and (len(tokens) >= 3 or "(" in text or "[" in text):
                out.append(stem)

    return out


def _expand_phrase_abbreviations(text: str, doc_abbr_pairs: list[tuple[str, str]]) -> list[str]:
    """Expand verified document short-form tokens embedded inside multi-word entity phrases.

    Handles e.g. ``concentrated ERP`` -> ``concentrated exposure and response prevention``,
    ``therapist-guided ICBT`` -> ``therapist-guided internet-delivered cognitive behavioral therapy``,
    and ``adolescents with AN`` -> ``adolescents with anorexia nervosa``.
    """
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
        # Handle hyphen-attached suffix like "MDMA-assisted" as well as standalone token "ERP".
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


def _parse_pharma_profile(text: str) -> dict | None:
    """Decompose a Medication or combination Treatment Plan name into active moieties & modifiers.

    Returns ``None`` if the phrase reduces to a generic drug class (e.g. ``oral antidepressant``)
    or contains no recognizable active drug token.
    """
    norm = normalize_morph(text)
    if not norm or "(" in norm or "[" in norm:
        return None
    if norm in _GENERIC_DRUG_CLASSES:
        return None

    route_groups: set[str] = set()
    release_groups: set[str] = set()
    working = f" {norm} "

    # Detect & strip release modifiers.
    for group_name, phrases in _PHARMA_RELEASE_GROUPS:
        for phr in sorted(phrases, key=len, reverse=True):
            pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
            if re.search(pat, working):
                release_groups.add(group_name)
                working = re.sub(pat, " ", working)

    # Detect & strip route/dosage-form modifiers.
    for group_name, phrases in _PHARMA_ROUTE_GROUPS:
        for phr in sorted(phrases, key=len, reverse=True):
            pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
            if re.search(pat, working):
                route_groups.add(group_name)
                working = re.sub(pat, " ", working)

    # Strip non-contrasting trial regimen modifiers (fixed-dose, once-daily, monotherapy).
    for phr in sorted(_PHARMA_NON_CONTRAST_MODIFIERS, key=len, reverse=True):
        pat = rf"(?<![a-z0-9]){re.escape(phr)}(?![a-z0-9])"
        working = re.sub(pat, " ", working)

    # Strip trailing combination regimen wrappers.
    working = re.sub(
        r"\b(?:combination\s+(?:treatment|therapy|regimen)|combination)\b",
        " ",
        working,
    )
    working = _SPACE_RE.sub(" ", working).strip(" ,;:-+")
    if not working or working in _GENERIC_DRUG_CLASSES:
        return None

    # Split multi-component combinations across explicit connectors.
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
        # Remove salt tokens within each component.
        part_tokens = [t for t in part.split() if t not in _PHARMA_SALTS]
        if len(part_tokens) != len(part.split()):
            any_salt_stripped = True
        cleaned_part = normalize_morph(" ".join(part_tokens))
        if not cleaned_part:
            continue
        # Split dual-INN hyphenated combinations such as "xanomeline-trospium" or "buprenorphine-naloxone",
        # while keeping prefixed compounds ("second-generation", "non-steroidal", "3,4-...") intact.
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
    # Abort moiety stripping if a single-component result collapsed onto a generic class
    # (e.g., "oral antidepressant" -> "antidepressant"). Multi-component combinations like
    # "esketamine nasal spray in conjunction with an oral antidepressant" remain distinct via
    # their specific drug component + full partner phrase.
    if len(moieties) == 1 and moieties[0] in _GENERIC_DRUG_CLASSES:
        return None

    canonical_moieties = tuple(sorted(dict.fromkeys(moieties)))
    return {
        "moieties": canonical_moieties,
        "route_groups": frozenset(route_groups),
        "release_groups": frozenset(release_groups),
        "had_salt": any_salt_stripped,
        "is_combo": len(canonical_moieties) >= 2,
    }


def _compute_contrasting_moieties(all_nodes: list[dict], doc_text: str) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    """Identify active moieties that appear with >=2 distinct routes or >=2 distinct release forms."""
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


def _extract_version_signature(name: str) -> tuple[frozenset[str], frozenset[str]]:
    """Extract numeric/year and Roman-numeral version tokens to avoid false merges."""
    norm = normalize_surface(name)
    nums = frozenset(_NUMERIC_TOKEN_RE.findall(norm))
    romans = frozenset(_ROMAN_VERSION_RE.findall(norm))
    return nums, romans


def _lookup_external_aliases(alias_map: dict | None, doc_id: str, label: str, surface_forms: set[str]) -> set[str]:
    """Resolve optional frozen external alias clusters (global and/or per-document)."""
    if not alias_map:
        return set()
    extra: set[str] = set()
    scopes = []
    if isinstance(alias_map.get("global"), dict):
        scopes.append(alias_map["global"])
    docs = alias_map.get("documents")
    if isinstance(docs, dict) and isinstance(docs.get(doc_id), dict):
        scopes.append(docs[doc_id])
    if label in alias_map and isinstance(alias_map[label], list):
        scopes.append({label: alias_map[label]})

    for scope in scopes:
        clusters = scope.get(label, [])
        if not isinstance(clusters, list):
            continue
        for cluster in clusters:
            if not isinstance(cluster, list):
                continue
            norm_cluster = {normalize_morph(item) for item in cluster if isinstance(item, str) and item.strip()}
            norm_cluster |= {normalize_surface(item) for item in cluster if isinstance(item, str) and item.strip()}
            if norm_cluster & surface_forms:
                extra |= norm_cluster
    return extra


@dataclass(frozen=True)
class EntitySignature:
    """Normalized representation of a single deduplicated entity for L2 matching."""

    label: str
    raw_name: str
    exact_key: str
    primary_keys: frozenset[str]
    alias_keys: frozenset[str]
    explicit_codes: frozenset[str]
    version_sig: tuple[frozenset[str], frozenset[str]]


def build_entity_signature(
    node: dict,
    doc_id: str,
    doc_text: str,
    doc_abbr_pairs: list[tuple[str, str]],
    alias_map: dict | None = None,
    *,
    route_conflicts: set[tuple[str, ...]] | None = None,
    release_conflicts: set[tuple[str, ...]] | None = None,
) -> EntitySignature:
    """Build deterministic primary and secondary alias keys for an entity node."""
    label = node["label"].strip()
    name = node["name"].strip()
    exact_key = normalize_basic(name)

    raw_candidates, explicit_codes = _decompose_entity_name(name, doc_text, label=label)
    explicit_aliases = node.get("aliases", [])
    if isinstance(explicit_aliases, list):
        for alias in explicit_aliases:
            if isinstance(alias, str) and alias.strip():
                more, more_codes = _decompose_entity_name(alias.strip(), doc_text, label=label)
                raw_candidates.extend(more)
                explicit_codes |= more_codes

    primary_keys: set[str] = set()
    secondary_keys: set[str] = set()

    def add_variants(text: str, target_set: set[str]) -> None:
        surf = normalize_surface(text)
        morph = normalize_morph(text)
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

    # Type-scoped controlled wrapper stripping (e.g., Assessment Scale trailing "score(s)").
    seed_for_wrappers = list(raw_candidates) + list(primary_keys) + list(secondary_keys)
    for cand in seed_for_wrappers:
        for stripped in _type_scoped_wrapper_variants(label, cand):
            add_variants(stripped, secondary_keys)

    # Re-link document abbreviations after wrapper stripping (e.g., "MMSE score" -> "MMSE" <-> full scale).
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
        r_conf = route_conflicts or set()
        rel_conf = release_conflicts or set()
        pharma_seeds = list(raw_candidates) + [k for k in (primary_keys | secondary_keys) if "(" not in k and "[" not in k]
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
                # Medication: always emit salt-stripped key preserving any conflicting route/release tag;
                # emit pure moiety key when no competing route/release of this moiety exists in the doc.
                kept_tags: list[str] = []
                if m_tuple in r_conf and prof["route_groups"]:
                    kept_tags.extend(f"route={g}" for g in sorted(prof["route_groups"]))
                if m_tuple in rel_conf and prof["release_groups"]:
                    kept_tags.extend(f"rel={g}" for g in sorted(prof["release_groups"]))
                if kept_tags:
                    secondary_keys.add(f"__moiety__:{m_base}|{'&'.join(kept_tags)}")
                else:
                    secondary_keys.add(f"__moiety__:{m_base}")

    all_keys = primary_keys | secondary_keys
    ext = _lookup_external_aliases(alias_map, doc_id, label, all_keys)
    if ext:
        primary_keys |= ext
        all_keys |= ext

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
    )


def entity_pair_weight(a: EntitySignature, b: EntitySignature) -> int:
    """Return matching weight between two same-label entities (0 = cannot match)."""
    if a.label != b.label:
        return 0
    if a.exact_key == b.exact_key:
        return 100
    # Prevent colliding distinct explicit codes (e.g., CAPS-5 vs CAPS-IV).
    if a.explicit_codes and b.explicit_codes and not (a.explicit_codes & b.explicit_codes):
        return 0
    # Prevent colliding distinct numeric versions/doses/years (e.g., CANMAT 2016 vs 2023, 56 mg vs 84 mg).
    if a.version_sig[0] and b.version_sig[0] and a.version_sig[0] != b.version_sig[0]:
        return 0
    # Prevent colliding distinct Roman versions (e.g., bipolar I vs bipolar II, DSM-IV vs DSM-V).
    if a.version_sig[1] and b.version_sig[1] and a.version_sig[1] != b.version_sig[1]:
        return 0
    # Prevent numeric vs Roman version cross-collision (e.g., DSM-5 vs CAPS-IV).
    if (a.version_sig[0] and b.version_sig[1] and not a.version_sig[1] and not b.version_sig[0]) or (
        a.version_sig[1] and b.version_sig[0] and not a.version_sig[0] and not b.version_sig[1]
    ):
        return 0
    if a.primary_keys & b.primary_keys:
        return 20
    if a.alias_keys & b.alias_keys:
        return 10
    return 0


def hungarian_max_weight_matching(weights: list[list[int]]) -> list[tuple[int, int]]:
    """Exact maximum-weight bipartite matching via Kuhn-Munkres (pure Python).

    ``weights`` is an ``n x m`` matrix of non-negative integer weights where ``0``
    means no allowed edge. Returns matched ``(row, col)`` pairs with weight > 0.
    """
    n = len(weights)
    m = len(weights[0]) if n else 0
    if n == 0 or m == 0:
        return []

    transposed = False
    if n > m:
        weights = [[weights[r][c] for r in range(n)] for c in range(m)]
        n, m = m, n
        transposed = True

    max_w = max(max(row) for row in weights)
    if max_w <= 0:
        return []

    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = (max_w + 1) * (n + m + 5)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = weights[i0 - 1]
            for j in range(1, m + 1):
                if not used[j]:
                    cur = (max_w - row_i0[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        i = p[j]
        if i > 0 and weights[i - 1][j - 1] > 0:
            if transposed:
                pairs.append((j - 1, i - 1))
            else:
                pairs.append((i - 1, j - 1))
    pairs.sort()
    return pairs


def _deduplicate_graph_entities(
    nodes: dict[str, dict],
    doc_id: str,
    doc_text: str,
    doc_abbr_pairs: list[tuple[str, str]],
    alias_map: dict | None = None,
    *,
    route_conflicts: set[tuple[str, ...]] | None = None,
    release_conflicts: set[tuple[str, ...]] | None = None,
) -> tuple[list[EntitySignature], dict[str, int]]:
    """Group nodes within a single graph into canonical within-document entity slots."""
    sigs: list[EntitySignature] = []
    node_to_slot: dict[str, int] = {}

    for node_id, node in nodes.items():
        sig = build_entity_signature(
            node,
            doc_id,
            doc_text,
            doc_abbr_pairs,
            alias_map=alias_map,
            route_conflicts=route_conflicts,
            release_conflicts=release_conflicts,
        )
        best_slot = None
        best_w = 0
        for idx, existing in enumerate(sigs):
            w = entity_pair_weight(existing, sig)
            if w > best_w:
                best_w = w
                best_slot = idx
        if best_slot is None:
            node_to_slot[node_id] = len(sigs)
            sigs.append(sig)
        else:
            prev = sigs[best_slot]
            merged_ver = (
                prev.version_sig[0] | sig.version_sig[0],
                prev.version_sig[1] | sig.version_sig[1],
            )
            sigs[best_slot] = EntitySignature(
                label=prev.label,
                raw_name=prev.raw_name,
                exact_key=prev.exact_key,
                primary_keys=prev.primary_keys | sig.primary_keys,
                alias_keys=prev.alias_keys | sig.alias_keys,
                explicit_codes=prev.explicit_codes | sig.explicit_codes,
                version_sig=merged_ver,
            )
            node_to_slot[node_id] = best_slot
    return sigs, node_to_slot


def align_document_graphs(
    doc_id: str,
    doc_text: str,
    ref_nodes: dict[str, dict],
    pred_nodes: dict[str, dict],
    alias_map: dict | None = None,
) -> dict:
    """Align reference and predicted entities 1-to-1 per label via Hungarian matching.

    Returns aligned canonical keys for both reference and prediction nodes,
    entity-level match diagnostics (exact vs alias), and slot metadata.
    """
    doc_abbr_pairs = extract_document_abbreviations(doc_text)
    all_doc_nodes = list(ref_nodes.values()) + list(pred_nodes.values())
    route_conflicts, release_conflicts = _compute_contrasting_moieties(all_doc_nodes, doc_text)

    ref_sigs, ref_node_to_slot = _deduplicate_graph_entities(
        ref_nodes,
        doc_id,
        doc_text,
        doc_abbr_pairs,
        alias_map=alias_map,
        route_conflicts=route_conflicts,
        release_conflicts=release_conflicts,
    )
    pred_sigs, pred_node_to_slot = _deduplicate_graph_entities(
        pred_nodes,
        doc_id,
        doc_text,
        doc_abbr_pairs,
        alias_map=alias_map,
        route_conflicts=route_conflicts,
        release_conflicts=release_conflicts,
    )

    ref_by_label: dict[str, list[int]] = {}
    pred_by_label: dict[str, list[int]] = {}
    for idx, sig in enumerate(ref_sigs):
        ref_by_label.setdefault(sig.label, []).append(idx)
    for idx, sig in enumerate(pred_sigs):
        pred_by_label.setdefault(sig.label, []).append(idx)

    ref_slot_to_key: dict[int, tuple] = {}
    pred_slot_to_key: dict[int, tuple] = {}
    matched_entities: list[dict] = []

    for label in sorted(set(ref_by_label) | set(pred_by_label)):
        r_indices = ref_by_label.get(label, [])
        p_indices = pred_by_label.get(label, [])
        if r_indices and p_indices:
            weights = [
                [entity_pair_weight(ref_sigs[ri], pred_sigs[pi]) for pi in p_indices]
                for ri in r_indices
            ]
            assignment = hungarian_max_weight_matching(weights)
        else:
            assignment = []

        matched_r = set()
        matched_p = set()
        for r_pos, p_pos in assignment:
            ri, pi = r_indices[r_pos], p_indices[p_pos]
            matched_r.add(ri)
            matched_p.add(pi)
            r_sig, p_sig = ref_sigs[ri], pred_sigs[pi]
            shared_key = ("ok", label, r_sig.exact_key)
            ref_slot_to_key[ri] = shared_key
            pred_slot_to_key[pi] = shared_key
            match_kind = "exact" if r_sig.exact_key == p_sig.exact_key else "alias"
            matched_entities.append({
                "label": label,
                "ref_name": r_sig.raw_name,
                "pred_name": p_sig.raw_name,
                "match_kind": match_kind,
            })

        for ri in r_indices:
            if ri not in matched_r:
                r_sig = ref_sigs[ri]
                ref_slot_to_key[ri] = ("ok", label, r_sig.exact_key)
        used_ref_keys = {ref_slot_to_key[ri] for ri in r_indices}
        for pi in p_indices:
            if pi not in matched_p:
                p_sig = pred_sigs[pi]
                key = ("ok", label, p_sig.exact_key)
                if key in used_ref_keys:
                    key = ("ok", label, f"{p_sig.exact_key} [unmatched_pred]")
                pred_slot_to_key[pi] = key

    ref_node_key = {nid: ref_slot_to_key[slot] for nid, slot in ref_node_to_slot.items()}
    pred_node_key = {nid: pred_slot_to_key[slot] for nid, slot in pred_node_to_slot.items()}

    return {
        "doc_abbreviations": doc_abbr_pairs,
        "ref_entity_items": {ref_slot_to_key[i]: (sig.label,) for i, sig in enumerate(ref_sigs)},
        "pred_entity_items": {pred_slot_to_key[i]: (sig.label,) for i, sig in enumerate(pred_sigs)},
        "ref_node_key": ref_node_key,
        "pred_node_key": pred_node_key,
        "matched_entities": matched_entities,
    }


def _canonicalize_relation_edge(
    source_key: tuple,
    relation: str,
    target_key: tuple,
    rules: OntologyClosureRules,
) -> tuple[tuple, str, tuple, str]:
    """Normalize a single relation edge under typed rewrites, inverse, and symmetric rules.

    Returns ``(norm_source_key, norm_relation, norm_target_key, origin)`` where
    ``origin`` is ``'original'``, ``'typed_rewrite'``, ``'inverse'``, or ``'symmetric'``.
    """
    inv_map = dict(rules.inverse_relations)
    origin = "original"
    s_key, rel, t_key = source_key, relation, target_key

    for src_types, match_rel, tgt_types, canon_rel, rev in rules.typed_edge_rewrites:
        if rel == match_rel and s_key[1] in src_types and t_key[1] in tgt_types:
            if rev:
                s_key, rel, t_key = t_key, canon_rel, s_key
            else:
                rel = canon_rel
            origin = "typed_rewrite"
            break

    if rel in inv_map:
        s_key, rel, t_key = t_key, inv_map[rel], s_key
        origin = "inverse"
    elif rel in rules.symmetric_relations:
        if (s_key[1], s_key[2]) > (t_key[1], t_key[2]):
            s_key, t_key = t_key, s_key
            origin = "symmetric"

    return s_key, rel, t_key, origin


def extract_aligned_relations(
    relations: list,
    nodes: dict[str, dict],
    node_key_map: dict[str, tuple],
    *,
    reference: bool,
    doc_id: str,
    metric_name: str,
) -> tuple[dict[tuple, tuple], list[tuple[tuple, str, tuple]]]:
    """Extract L2 entity-aligned relations as a deduplicated key->category dict."""
    items: dict[tuple, tuple] = {}
    valid_edges: list[tuple[tuple, str, tuple]] = []

    for i, edge in enumerate(relations):
        if not isinstance(edge, dict):
            if reference:
                raise ValueError(f"reference {doc_id} {metric_name}: malformed relation")
            items[("invalid", "relation", i)] = ("__invalid__",)
            continue
        source_id = str(edge["source"]) if edge.get("source") is not None else None
        target_id = str(edge["target"]) if edge.get("target") is not None else None
        rel = edge.get("relation")
        if (
            source_id not in nodes
            or target_id not in nodes
            or not isinstance(rel, str)
            or not rel.strip()
        ):
            if reference:
                raise ValueError(f"reference {doc_id} {metric_name}: missing or ambiguous endpoint or relation label")
            items[("invalid", "relation", i)] = ("__invalid__",)
            continue

        rel = rel.strip()
        s_key = node_key_map[source_id]
        t_key = node_key_map[target_id]
        sl, sname = s_key[1], s_key[2]
        tl, tname = t_key[1], t_key[2]
        key = ("ok", sl, sname, rel, tl, tname)
        items[key] = (sl, rel, tl)
        valid_edges.append((s_key, rel, t_key))

    return items, valid_edges


def _edge_tuple_key(s_key: tuple, rel: str, t_key: tuple) -> tuple:
    return ("ok", s_key[1], s_key[2], rel, t_key[1], t_key[2])


def _materialize_single_graph_closure(
    valid_edges: list[tuple[tuple, str, tuple]],
    rules: OntologyClosureRules,
    *,
    include_non_hierarchy_chains: bool = True,
) -> tuple[set[tuple[tuple, str, tuple]], dict[tuple, str]]:
    """Compute single-graph canonical edge set and provenance with ``has_subsymptom`` projection."""
    edge_set: set[tuple[tuple, str, tuple]] = set()
    provenance: dict[tuple, str] = {}
    expanded_hierarchy_edges: set[tuple[tuple, str, tuple]] = set()

    for s_key, rel, t_key in valid_edges:
        ns, nrel, nt, origin = _canonicalize_relation_edge(s_key, rel, t_key, rules)
        edge_set.add((ns, nrel, nt))
        ek = _edge_tuple_key(ns, nrel, nt)
        if ek not in provenance or origin == "original":
            provenance[ek] = origin

    changed = True
    while changed:
        changed = False
        new_edges: list[tuple[tuple, str, tuple, str]] = []

        by_rel: dict[str, list[tuple[tuple, tuple]]] = {}
        for s_key, rel, t_key in edge_set:
            by_rel.setdefault(rel, []).append((s_key, t_key))

        # 1. Transitive closure (e.g., has_subsymptom, subtype_of)
        for rel in rules.transitive_relations:
            if not include_non_hierarchy_chains and rel != "has_subsymptom":
                continue
            pairs = by_rel.get(rel, [])
            if len(pairs) < 2:
                continue
            origin_tag = "transitive" if rel == "has_subsymptom" else "non_hier_chain"
            adj: dict[tuple, list[tuple]] = {}
            for u, v in pairs:
                adj.setdefault(u, []).append(v)
            for u, v in pairs:
                for w in adj.get(v, ()):
                    if u != w and (u, rel, w) not in edge_set:
                        new_edges.append((u, rel, w, origin_tag))

        # 2. Shared-source property chains: (X, r1, S) & (X, r2, D) -> (S, r_out, D)
        for r1, r2, r_out in rules.shared_source_chains:
            is_hier = r1 == "has_subsymptom"
            if not include_non_hierarchy_chains and not is_hier:
                continue
            p1 = by_rel.get(r1, [])
            p2 = by_rel.get(r2, [])
            if not p1 or not p2:
                continue
            origin_tag = "property_chain" if is_hier else "non_hier_chain"
            r2_by_src: dict[tuple, list[tuple]] = {}
            for x, d in p2:
                r2_by_src.setdefault(x, []).append(d)
            for x, s in p1:
                targets = r2_by_src.get(x, ())
                if targets and is_hier:
                    expanded_hierarchy_edges.add((x, r1, s))
                for d in targets:
                    if s != d:
                        ns, nrel, nt, _ = _canonicalize_relation_edge(s, r_out, d, rules)
                        if (ns, nrel, nt) not in edge_set:
                            new_edges.append((ns, nrel, nt, origin_tag))

        # 3. Sequential property chains: (U, r1, M) & (M, r2, V) -> (U, r_out, V)
        for r1, r2, r_out in rules.sequential_chains:
            is_hier = (r1 == "has_subsymptom") or (r2 == "has_subsymptom")
            if not include_non_hierarchy_chains and not is_hier:
                continue
            p1 = by_rel.get(r1, [])
            p2 = by_rel.get(r2, [])
            if not p1 or not p2:
                continue
            origin_tag = "property_chain" if is_hier else "non_hier_chain"
            r2_by_src = {}
            for x, s in p2:
                r2_by_src.setdefault(x, []).append(s)
            for p_node, x in p1:
                for s in r2_by_src.get(x, ()):
                    if r2 == "has_subsymptom":
                        expanded_hierarchy_edges.add((x, r2, s))
                    if p_node != s:
                        ns, nrel, nt, _ = _canonicalize_relation_edge(p_node, r_out, s, rules)
                        if (ns, nrel, nt) not in edge_set:
                            new_edges.append((ns, nrel, nt, origin_tag))

        for ns, nrel, nt, origin in new_edges:
            if (ns, nrel, nt) not in edge_set:
                edge_set.add((ns, nrel, nt))
                ek = _edge_tuple_key(ns, nrel, nt)
                provenance.setdefault(ek, origin)
                changed = True

    kept_edges = {e for e in edge_set if e not in expanded_hierarchy_edges}
    return kept_edges, provenance


def _edges_to_items(
    edges: set[tuple[tuple, str, tuple]],
    provenance: dict[tuple, str],
    invalid_items: dict[tuple, tuple],
) -> tuple[dict[tuple, tuple], dict[tuple, str]]:
    items: dict[tuple, tuple] = dict(invalid_items)
    kept_provenance: dict[tuple, str] = {}
    for s_key, rel, t_key in edges:
        ek = _edge_tuple_key(s_key, rel, t_key)
        items[ek] = (s_key[1], rel, t_key[1])
        kept_provenance[ek] = provenance.get(ek, "original")
    return items, kept_provenance


def compute_ontology_closure_relations(
    valid_edges: list[tuple[tuple, str, tuple]],
    invalid_items: dict[tuple, tuple],
    rules: OntologyClosureRules = DEFAULT_CLOSURE_RULES,
) -> tuple[dict[tuple, tuple], dict[tuple, str]]:
    """Apply L3 single-graph deterministic ontology closure to entity-aligned edges."""
    kept_edges, provenance = _materialize_single_graph_closure(
        valid_edges, rules, include_non_hierarchy_chains=False
    )
    return _edges_to_items(kept_edges, provenance, invalid_items)


def reconcile_ontology_closure_pair(
    ref_valid_edges: list[tuple[tuple, str, tuple]],
    pred_valid_edges: list[tuple[tuple, str, tuple]],
    *,
    ref_invalid_items: dict[tuple, tuple] | None = None,
    pred_invalid_items: dict[tuple, tuple] | None = None,
    rules: OntologyClosureRules = DEFAULT_CLOSURE_RULES,
) -> tuple[dict[tuple, tuple], dict[tuple, tuple], dict[tuple, str], dict[tuple, str]]:
    """Compute symmetric L3 pair-reconciled closure sets for ``(reference, prediction)``.

    Handles non-1-to-1 / multi-hop / triangle redundancy symmetrically:
    1. **Transitive reduction on shared chains**: When both sides contain the 2-hop
       premises ``(u, r1, m)`` and ``(m, r2, v)`` (or transitive hops), any derived
       shortcut ``(u, r_out, v)`` not explicitly asserted on both sides is folded
       out so neither side is penalized for omitting or explicitly adding it, nor
       is TP inflated.
    2. **Cross-granularity bridge folding**: When one side expresses ``(u, r_out, v)``
       via ``(u, r1, m) + (m, r2, v)`` while the other side expresses ``(u, r_out, v)``
       directly without the bridge ``(u, r1, m)``, the fine-grained bridge ``(u, r1, m)``
       is folded into ``(u, r_out, v)``.
    3. **Reversible symptom-relief triangle folding**: Configured via
       ``rules.symptom_relief_triangles``.
    """
    ref_edges, ref_prov = _materialize_single_graph_closure(
        ref_valid_edges, rules, include_non_hierarchy_chains=True
    )
    pred_edges, pred_prov = _materialize_single_graph_closure(
        pred_valid_edges, rules, include_non_hierarchy_chains=True
    )

    # Prune purely synthetic non-hierarchy derived edges that do not bridge to any edge
    # on the opposite side (prevents denominator inflation when neither side asserted them),
    # and normalize surviving bridge provenance tag to 'property_chain'.
    ref_unmatched_synth = {
        e for e in ref_edges
        if ref_prov.get(_edge_tuple_key(*e)) == "non_hier_chain" and e not in pred_edges
    }
    pred_unmatched_synth = {
        e for e in pred_edges
        if pred_prov.get(_edge_tuple_key(*e)) == "non_hier_chain" and e not in ref_edges
    }
    ref_edges -= ref_unmatched_synth
    pred_edges -= pred_unmatched_synth
    for prov_map in (ref_prov, pred_prov):
        for k, v in list(prov_map.items()):
            if v == "non_hier_chain":
                prov_map[k] = "property_chain"

    drop_ref: set[tuple[tuple, str, tuple]] = set()
    drop_pred: set[tuple[tuple, str, tuple]] = set()

    # A. Transitive-relation shortcut reconciliation (e.g., subtype_of 2-hop vs 1-hop).
    for rel in rules.transitive_relations:
        if rel == "has_subsymptom":
            continue
        for own_edges, opp_edges, own_drop, opp_drop, own_prov, opp_prov in (
            (ref_edges, pred_edges, drop_ref, drop_pred, ref_prov, pred_prov),
            (pred_edges, ref_edges, drop_pred, drop_ref, pred_prov, ref_prov),
        ):
            adj: dict[tuple, list[tuple]] = {}
            for u, r, v in own_edges:
                if r == rel:
                    adj.setdefault(u, []).append(v)
            for u, mids in adj.items():
                for m in mids:
                    for v in adj.get(m, ()):
                        if u == v:
                            continue
                        alpha = (u, rel, m)
                        beta = (m, rel, v)
                        gamma = (u, rel, v)
                        if gamma not in own_edges:
                            continue
                        ek_g = _edge_tuple_key(*gamma)
                        if alpha in opp_edges and beta in opp_edges:
                            if own_prov.get(ek_g) != "original" or opp_prov.get(ek_g) != "original":
                                own_drop.add(gamma)
                                opp_drop.add(gamma)

    # B. Sequential property-chain reconciliation (non-has_subsymptom triangles).
    for r1, r2, r_out in rules.sequential_chains:
        if r1 == "has_subsymptom" or r2 == "has_subsymptom":
            continue
        for own_edges, opp_edges, own_drop, opp_drop, own_prov, opp_prov in (
            (ref_edges, pred_edges, drop_ref, drop_pred, ref_prov, pred_prov),
            (pred_edges, ref_edges, drop_pred, drop_ref, pred_prov, ref_prov),
        ):
            r1_pairs = [(u, m) for u, r, m in own_edges if r == r1]
            if not r1_pairs:
                continue
            r2_by_src: dict[tuple, list[tuple]] = {}
            for m, r, v in own_edges:
                if r == r2:
                    r2_by_src.setdefault(m, []).append(v)
            if not r2_by_src:
                continue

            for u, m in r1_pairs:
                for v in r2_by_src.get(m, ()):
                    if u == v or u == m or m == v:
                        continue
                    alpha = (u, r1, m)
                    beta = (m, r2, v)
                    ns, nrel, nt, _ = _canonicalize_relation_edge(u, r_out, v, rules)
                    gamma = (ns, nrel, nt)
                    if gamma == alpha or gamma == beta or gamma not in own_edges:
                        continue
                    ek_g = _edge_tuple_key(*gamma)

                    if alpha in opp_edges and beta in opp_edges:
                        # Both sides share the 2-hop chain: drop derived/unilateral redundant shortcut.
                        if own_prov.get(ek_g) != "original" or opp_prov.get(ek_g) != "original":
                            own_drop.add(gamma)
                            opp_drop.add(gamma)
                    elif gamma in opp_edges and alpha not in opp_edges:
                        # Opposite side expressed the coarse 1-hop conclusion directly: fold bridge alpha into gamma.
                        own_drop.add(alpha)
                        own_prov[ek_g] = "property_chain"

    # C. Reversible symptom-relief triangle redundancy folding.
    if rules.symptom_relief_triangles:
        union_edges = ref_edges | pred_edges
        for sym_rel, sym_to_dis_rel, ind_rels in rules.symptom_relief_triangles:
            sym_to_diseases: dict[tuple, list[tuple]] = {}
            for s, r, d in union_edges:
                if r == sym_to_dis_rel:
                    sym_to_diseases.setdefault(s, []).append(d)
            if not sym_to_diseases:
                continue

            ref_ind_pairs = {(m, d) for m, r, d in ref_edges if r in ind_rels}
            pred_ind_pairs = {(m, d) for m, r, d in pred_edges if r in ind_rels}
            shared_ind_pairs = ref_ind_pairs & pred_ind_pairs
            if not shared_ind_pairs:
                continue

            for own_edges, opp_edges, own_drop in (
                (ref_edges, pred_edges, drop_ref),
                (pred_edges, ref_edges, drop_pred),
            ):
                for s, r, m in own_edges:
                    if r != sym_rel or (s, r, m) in opp_edges:
                        continue
                    for d in sym_to_diseases.get(s, ()):
                        if (m, d) in shared_ind_pairs:
                            own_drop.add((s, r, m))
                            break

    final_ref = ref_edges - drop_ref
    final_pred = pred_edges - drop_pred

    ref_items, ref_kept_prov = _edges_to_items(final_ref, ref_prov, ref_invalid_items or {})
    pred_items, pred_kept_prov = _edges_to_items(final_pred, pred_prov, pred_invalid_items or {})
    return ref_items, pred_items, ref_kept_prov, pred_kept_prov
