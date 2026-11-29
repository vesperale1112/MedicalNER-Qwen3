"""Deterministic entity alignment (L2) and ontology-closure alignment (L3).

Pure Python standard-library implementation designed to run alongside strict
``graph`` scoring without modifying strict metrics or relying on external LLMs.

- **L2 (``graph_aligned``)**: Document-anchored abbreviation extraction
  (Schwartz-Hearst + verified biomedical code aliases), conservative English
  morphological normalization, explicit entity/external alias clusters, and
  exact 1-to-1 maximum-weight bipartite matching (Hungarian algorithm) within
  each entity type.
- **L3 (``graph_closure``)**: Deterministic schema-level logical equivalence
  applied on top of L2-aligned entities: symmetric relation canonicalization,
  exact inverse relation normalization, and safe ``has_subsymptom`` property
  chains. Medically unsafe inferences (such as propagating compound therapy
  indications to auxiliary ingredients or crossing Disease/Symptom types) are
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
    r"(?:%|mg|g|ml|mcg|µg|ug|iu|mmhg|kg|cm|mm|days?|weeks?|months?|years?|hours?|h|d|w|y)"
    r"(?:/[a-z]+)?)\s*$",
    re.IGNORECASE,
)

# Suffixes that end in "s" in their singular medical/English form.
_NON_PLURAL_SUFFIXES = (
    "ss", "us", "is", "osis", "asis", "itis", "ics", "news", "series",
    "species", "lens", "status", "dosage", "plus", "minus", "versus",
)

_PAREN_RE = re.compile(r"\(([^()]+)\)")
_DASH_RE = re.compile(r"[‐‑‒–—−]")
_SPACE_RE = re.compile(r"\s+")
_NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ROMAN_VERSION_RE = re.compile(r"\b(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\b", re.IGNORECASE)


@dataclass(frozen=True)
class OntologyClosureRules:
    """Deterministic OWL-style schema equivalence rules for L3 scoring.

    The defaults follow MedicalNER schemas v3.1.0 (schema1026.xlsx) and v3.2.0
    (schema1115.xlsx), strictly excluding clinically unsafe propagations.
    """

    symmetric_relations: frozenset[str] = frozenset({
        "co_occurs_with",
        "combined_with",
        "differentiates_from",
        "interacts_with",
    })
    # Maps inverse relation -> canonical relation (endpoints are reversed).
    inverse_relations: tuple[tuple[str, str], ...] = (
        ("follows", "precedes"),
        ("contraindicated_for", "contraindicated_in"),
        ("recommended_by", "based_on"),
    )
    # Transitive relations: (A, r, B) & (B, r, C) -> (A, r, C)
    transitive_relations: frozenset[str] = frozenset({
        "has_subsymptom",
    })
    # Shared-source chains: (X, r1, S) & (X, r2, D) -> (S, r_out, D)
    # Encodes r1^-1 o r2 <= r_out (e.g., has_subsymptom^-1 o is_symptom_of <= is_symptom_of).
    shared_source_chains: tuple[tuple[str, str, str], ...] = (
        ("has_subsymptom", "is_symptom_of", "is_symptom_of"),
    )
    # Sequential chains: (P, r1, X) & (X, r2, S) -> (P, r_out, S)
    # Encodes r1 o r2 <= r_out (e.g., presents_with o has_subsymptom <= presents_with).
    sequential_chains: tuple[tuple[str, str, str], ...] = (
        ("presents_with", "has_subsymptom", "presents_with"),
    )


DEFAULT_CLOSURE_RULES = OntologyClosureRules()


def normalize_basic(value: str) -> str:
    """Strict baseline normalization identical to ``evaluate._name``."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _fold_diacritics(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_surface(value: str) -> str:
    """Mild punctuation/dash/whitespace normalization without changing meaning."""
    text = unicodedata.normalize("NFKC", value)
    text = _DASH_RE.sub("-", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s*-\s*", "-", text)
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
        # Handles e.g. episodes -> episode, scales -> scale, diseases -> disease,
        # outcomes -> outcome, doses -> dose, states -> state.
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
    # Singularize the trailing token (including after hyphen if hyphenated).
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
    # Plain capitalized English word (e.g., "Adults") is not an acronym.
    if sf.isalpha() and sf[0].isupper() and sf[1:].islower():
        return False
    return True


def _is_brand_or_code_token(token: str) -> bool:
    """Single-token drug code or proprietary name (e.g., SPN-812, KarXT, CAPS-5)."""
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
            # Map offset back to raw window (diacritic folding can change length slightly only for rare chars,
            # so align by word count from the end for safety).
            suffix_words = window[l_idx:].strip(" ,;:-–—").split()
            if suffix_words:
                lf = " ".join(words[-len(suffix_words):]).strip(" ,;:-–—")
                if len(lf) > len(short_form) and short_form.lower() not in lf.lower().split():
                    return lf
    return None


def extract_document_abbreviations(text: str) -> list[tuple[str, str]]:
    """Extract verified ``(long_form, short_form)`` pairs defined in ``text``.

    Uses Schwartz-Hearst on parentheticals plus conservative biomedical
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

    for match in _PAREN_RE.finditer(text):
        inside = match.group(1).strip()
        if not inside:
            continue
        inside_core = re.split(r"\s*[;,]\s*", inside, maxsplit=1)[0].strip()
        left_raw = text[max(0, match.start() - 180):match.start()]
        # Truncate left context at sentence boundaries.
        left = re.split(r"[.!?\n;:]", left_raw)[-1].strip()
        if not left:
            continue

        # 1. Standard Schwartz-Hearst: Long Form (SF)
        if _is_valid_short_form(inside_core):
            lf = _schwartz_hearst_match(inside_core, left)
            if lf:
                record_pair(lf, inside_core)
                continue

        # 2. Reversed biomedical code definition: CODE (Long Name), e.g., SPN-812 (viloxazine extended-release)
        left_tokens = left.split()
        if left_tokens and _is_brand_or_code_token(left_tokens[-1]) and _is_clean_long_phrase(inside):
            # Ensure inside is not itself a short acronym or qualifier.
            if not _is_valid_short_form(inside):
                record_pair(inside, left_tokens[-1])
                continue

        # 3. Proprietary/code alias in parens: Chemical/Scale Name (Code), e.g., xanomeline-trospium chloride (KarXT)
        if _is_brand_or_code_token(inside_core):
            # Take trailing clause up to comma/preposition cue.
            clause = re.split(r",|\b(?:for|of|in|with|to|from|using|versus|vs\.?|or|and)\b", left)[-1].strip()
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


def _decompose_entity_name(name: str, doc_text: str) -> tuple[list[str], set[str]]:
    """Return candidate surface strings derived from verified abbr/code syntax inside ``name``.

    Also returns any explicit short-form codes attached to the full entity so
    distinct versioned entities (e.g., CAPS-5 vs CAPS-IV) never merge.
    """
    candidates: list[str] = [name]
    explicit_codes: set[str] = set()

    # Handle parenthetical abbreviations/codes inside the entity name itself.
    if "(" in name and ")" in name:
        stripped_parts: list[str] = []
        last_end = 0
        any_stripped = False
        for match in _PAREN_RE.finditer(name):
            inside = match.group(1).strip()
            inside_core = re.split(r"\s*[;,]\s*", inside, maxsplit=1)[0].strip()
            left = name[:match.start()].strip()
            right = name[match.end():].strip()

            # Case 1: LF (SF) via Schwartz-Hearst
            lf_match = _schwartz_hearst_match(inside_core, left) if _is_valid_short_form(inside_core) else None
            if lf_match:
                stripped_parts.append(name[last_end:match.start()])
                last_end = match.end()
                any_stripped = True
                # Only emit SF as a standalone alias when SF abbreviates the ENTIRE entity
                # (prevents e.g. "difficult-to-treat OCD" from collapsing onto bare "OCD").
                if not right and _covers_full_left(lf_match, left):
                    candidates.append(inside_core)
                    explicit_codes.add(normalize_surface(inside_core))
                continue

            # Case 2: Proprietary/code token in parens, e.g., xanomeline-trospium chloride (KarXT)
            if _is_brand_or_code_token(inside_core) and _is_clean_long_phrase(left):
                if (not doc_text) or (inside_core in doc_text) or (inside_core.lower() in doc_text.lower()):
                    stripped_parts.append(name[last_end:match.start()])
                    last_end = match.end()
                    any_stripped = True
                    if not right:
                        candidates.append(inside_core)
                        explicit_codes.add(normalize_surface(inside_core))
                    continue

            # Case 3: Reversed CODE (Long Form), e.g., SPN-812 (viloxazine extended-release)
            if not right and _is_brand_or_code_token(left) and _is_clean_long_phrase(inside):
                candidates.append(left)
                candidates.append(inside)
                explicit_codes.add(normalize_surface(left))
                stripped_parts.append(name[last_end:match.end()])
                last_end = match.end()
                continue

            # Otherwise keep the parenthetical verbatim (clinical qualifier, dose, subtype).
            stripped_parts.append(name[last_end:match.end()])
            last_end = match.end()

        if any_stripped:
            stripped_parts.append(name[last_end:])
            cleaned = _SPACE_RE.sub(" ", "".join(stripped_parts)).strip()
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
    # Also allow flat mapping {label: [[alias1, alias2, ...], ...]}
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
    alias_keys: frozenset[str]
    explicit_codes: frozenset[str]
    version_sig: tuple[frozenset[str], frozenset[str]]


def build_entity_signature(
    node: dict,
    doc_id: str,
    doc_text: str,
    doc_abbr_pairs: list[tuple[str, str]],
    alias_map: dict | None = None,
) -> EntitySignature:
    """Build deterministic alias keys for an entity node."""
    label = node["label"].strip()
    name = node["name"].strip()
    exact_key = normalize_basic(name)

    raw_candidates, explicit_codes = _decompose_entity_name(name, doc_text)
    explicit_aliases = node.get("aliases", [])
    if isinstance(explicit_aliases, list):
        for alias in explicit_aliases:
            if isinstance(alias, str) and alias.strip():
                more, more_codes = _decompose_entity_name(alias.strip(), doc_text)
                raw_candidates.extend(more)
                explicit_codes |= more_codes

    keys: set[str] = set()

    def add_variants(text: str) -> None:
        surf = normalize_surface(text)
        morph = normalize_morph(text)
        if surf:
            keys.add(surf)
            keys.add(_hyphen_collapsed(surf))
        if morph:
            keys.add(morph)
            keys.add(_hyphen_collapsed(morph))

    for cand in raw_candidates:
        add_variants(cand)

    # Expand with document-level verified (LF, SF) pairs.
    for lf, sf in doc_abbr_pairs:
        lf_forms = {normalize_surface(lf), normalize_morph(lf), _hyphen_collapsed(normalize_morph(lf))}
        sf_forms = {normalize_surface(sf), normalize_morph(sf)}
        if keys & lf_forms:
            keys |= sf_forms
        if keys & sf_forms:
            keys |= lf_forms

    # Expand with optional frozen external alias clusters.
    ext = _lookup_external_aliases(alias_map, doc_id, label, keys)
    if ext:
        keys |= ext

    # Compute version signature from the cleaned (non-paren-abbr) primary name if available.
    primary_for_version = raw_candidates[-1] if len(raw_candidates) > 1 and "(" not in raw_candidates[-1] else name
    return EntitySignature(
        label=label,
        raw_name=name,
        exact_key=exact_key,
        alias_keys=frozenset(keys),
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
    # Prevent colliding distinct numeric versions/years (e.g., CANMAT 2016 vs CANMAT 2023).
    if a.version_sig[0] and b.version_sig[0] and a.version_sig[0] != b.version_sig[0]:
        return 0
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

    # Convert maximization to minimization over non-negative costs.
    # Pad implicitly using square-like potentials over m columns.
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
        row_i = weights[i - 1]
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
) -> tuple[list[EntitySignature], dict[str, int]]:
    """Group nodes within a single graph into canonical within-document entity slots."""
    sigs: list[EntitySignature] = []
    node_to_slot: dict[str, int] = {}

    for node_id, node in nodes.items():
        sig = build_entity_signature(node, doc_id, doc_text, doc_abbr_pairs, alias_map=alias_map)
        matched_slot = None
        for idx, existing in enumerate(sigs):
            if entity_pair_weight(existing, sig) > 0:
                matched_slot = idx
                break
        if matched_slot is None:
            node_to_slot[node_id] = len(sigs)
            sigs.append(sig)
        else:
            # Merge alias keys into the canonical slot while keeping the first exact key/raw name.
            prev = sigs[matched_slot]
            sigs[matched_slot] = EntitySignature(
                label=prev.label,
                raw_name=prev.raw_name,
                exact_key=prev.exact_key,
                alias_keys=prev.alias_keys | sig.alias_keys,
                explicit_codes=prev.explicit_codes | sig.explicit_codes,
                version_sig=prev.version_sig,
            )
            node_to_slot[node_id] = matched_slot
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
    ref_sigs, ref_node_to_slot = _deduplicate_graph_entities(
        ref_nodes, doc_id, doc_text, doc_abbr_pairs, alias_map=alias_map
    )
    pred_sigs, pred_node_to_slot = _deduplicate_graph_entities(
        pred_nodes, doc_id, doc_text, doc_abbr_pairs, alias_map=alias_map
    )

    # Group slot indices by entity label so matching never crosses types.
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
            # Shared canonical key uses reference exact key (unique per label).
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
    """Normalize a single relation edge under symmetric and inverse rules.

    Returns ``(norm_source_key, norm_relation, norm_target_key, origin)`` where
    ``origin`` is ``'original'``, ``'symmetric'``, or ``'inverse'``.
    """
    inv_map = dict(rules.inverse_relations)
    origin = "original"
    s_key, rel, t_key = source_key, relation, target_key

    if rel in inv_map:
        s_key, rel, t_key = t_key, inv_map[rel], s_key
        origin = "inverse"
    elif rel in rules.symmetric_relations:
        # Canonical undirected ordering across (label, canonical_name).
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


def compute_ontology_closure_relations(
    valid_edges: list[tuple[tuple, str, tuple]],
    invalid_items: dict[tuple, tuple],
    rules: OntologyClosureRules = DEFAULT_CLOSURE_RULES,
) -> tuple[dict[tuple, tuple], dict[tuple, str]]:
    """Apply L3 deterministic ontology closure to entity-aligned edges.

    Performs symmetric/inverse canonicalization and fixpoint property-chain
    materialization, then projects expanded hierarchy branches (``has_subsymptom``
    edges that fired a concrete disease/patient chain) into their derived leaf
    edges to avoid denominator inflation and double-counting while keeping
    parent-to-disease edges and standalone hierarchies intact.

    Returns ``(items, provenance)`` where ``items`` maps each canonical edge key
    to its category ``(source_type, relation, target_type)`` and ``provenance``
    records whether each key came from ``'original'``, ``'symmetric'``,
    ``'inverse'``, ``'transitive'``, or ``'property_chain'``.
    """
    edge_set: set[tuple[tuple, str, tuple]] = set()
    provenance: dict[tuple, str] = {}
    expanded_hierarchy_edges: set[tuple[tuple, str, tuple]] = set()

    def _edge_key(s_key: tuple, rel: str, t_key: tuple) -> tuple:
        return ("ok", s_key[1], s_key[2], rel, t_key[1], t_key[2])

    for s_key, rel, t_key in valid_edges:
        ns, nrel, nt, origin = _canonicalize_relation_edge(s_key, rel, t_key, rules)
        edge_set.add((ns, nrel, nt))
        ek = _edge_key(ns, nrel, nt)
        if ek not in provenance or origin == "original":
            provenance[ek] = origin

    # Fixpoint closure over transitive relations and property chains.
    changed = True
    while changed:
        changed = False
        new_edges: list[tuple[tuple, str, tuple, str]] = []

        by_rel: dict[str, list[tuple[tuple, tuple]]] = {}
        for s_key, rel, t_key in edge_set:
            by_rel.setdefault(rel, []).append((s_key, t_key))

        # 1. Transitive closure (e.g., has_subsymptom)
        for rel in rules.transitive_relations:
            pairs = by_rel.get(rel, [])
            if len(pairs) < 2:
                continue
            adj: dict[tuple, list[tuple]] = {}
            for u, v in pairs:
                adj.setdefault(u, []).append(v)
            for u, v in pairs:
                for w in adj.get(v, ()):
                    if u != w and (u, rel, w) not in edge_set:
                        new_edges.append((u, rel, w, "transitive"))

        # 2. Shared-source property chains: (X, r1, S) & (X, r2, D) -> (S, r_out, D)
        for r1, r2, r_out in rules.shared_source_chains:
            p1 = by_rel.get(r1, [])
            p2 = by_rel.get(r2, [])
            if not p1 or not p2:
                continue
            r2_by_src: dict[tuple, list[tuple]] = {}
            for x, d in p2:
                r2_by_src.setdefault(x, []).append(d)
            for x, s in p1:
                targets = r2_by_src.get(x, ())
                if targets:
                    expanded_hierarchy_edges.add((x, r1, s))
                for d in targets:
                    if s != d:
                        ns, nrel, nt, _ = _canonicalize_relation_edge(s, r_out, d, rules)
                        if (ns, nrel, nt) not in edge_set:
                            new_edges.append((ns, nrel, nt, "property_chain"))

        # 3. Sequential property chains: (P, r1, X) & (X, r2, S) -> (P, r_out, S)
        for r1, r2, r_out in rules.sequential_chains:
            p1 = by_rel.get(r1, [])
            p2 = by_rel.get(r2, [])
            if not p1 or not p2:
                continue
            r2_by_src = {}
            for x, s in p2:
                r2_by_src.setdefault(x, []).append(s)
            for p_node, x in p1:
                for s in r2_by_src.get(x, ()):
                    expanded_hierarchy_edges.add((x, r2, s))
                    if p_node != s:
                        ns, nrel, nt, _ = _canonicalize_relation_edge(p_node, r_out, s, rules)
                        if (ns, nrel, nt) not in edge_set:
                            new_edges.append((ns, nrel, nt, "property_chain"))

        for ns, nrel, nt, origin in new_edges:
            if (ns, nrel, nt) not in edge_set:
                edge_set.add((ns, nrel, nt))
                ek = _edge_key(ns, nrel, nt)
                provenance.setdefault(ek, origin)
                changed = True

    items: dict[tuple, tuple] = dict(invalid_items)
    kept_provenance: dict[tuple, str] = {}
    for edge in edge_set:
        if edge in expanded_hierarchy_edges:
            continue
        s_key, rel, t_key = edge
        ek = _edge_key(s_key, rel, t_key)
        items[ek] = (s_key[1], rel, t_key[1])
        kept_provenance[ek] = provenance.get(ek, "original")

    return items, kept_provenance
