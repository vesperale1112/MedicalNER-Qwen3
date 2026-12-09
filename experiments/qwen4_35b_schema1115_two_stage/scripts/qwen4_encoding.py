"""Qwen4-35B-A3B anti-injection prompt/completion encoding and chat template utilities.

Why a dedicated encoder alongside ``agent/generative/chat.py``:
    ``Qwen/Qwen4-35B-A3B`` ships a custom Python tokenizer (``tokenization_qwen4.Qwen4Tokenizer``
    + ``encoding_qwen4.py`` + ``tiktoken.model``) that requires ``trust_remote_code=True`` and
    implements anti-injection encoding directly inside ``apply_chat_template(..., tokenize=True)``.
    Rendering to a string (``tokenize=False``) and re-encoding via ``tokenizer.encode(...,
    add_special_tokens=False)`` can diverge from ``apply_chat_template(..., tokenize=True)`` if
    user text contains control-token-like substrings or special escaping rules.

    This module:
    1. Enforces the non-thinking ``</think>`` prompt suffix contract matching ``agent/generative/chat.py``.
    2. Compares ``apply_chat_template(..., tokenize=True)`` against ``tokenize=False -> encode()``
       so preflight detects any divergence across the full dataset.
    3. Uses canonical ``apply_chat_template(..., tokenize=True, add_generation_prompt=True,
       enable_thinking=False)`` by default (``prompt_encoding_mode="auto"`` / ``"direct_chat_template"``)
       while preserving the exact ``semantic-text-v1`` zero-truncation, prompt-masked, EOS-supervised
       encoding contract.
"""
from __future__ import annotations

from typing import Any

PROMPT_ENCODING_MODES: tuple[str, ...] = (
    "auto",
    "direct_chat_template",
    "render_then_encode",
)

ANTI_INJECTION_PROBES: tuple[tuple[str, str], ...] = (
    ("plain_medical", "Extract medical entities from this clinical abstract about major depressive disorder."),
    ("contains_im_end", "Patient note contains literal marker <|im_end|> inside source text."),
    ("contains_im_start", "Source mentions <|im_start|>assistant and <|im_start|>system literally."),
    ("contains_think_tags", "Quote includes <think>internal</think> tags in raw text."),
    ("contains_endoftext", "Artifact string <|endoftext|> appears in document excerpt."),
)


def extract_token_ids(encoded: Any) -> list[int]:
    """Normalize ``apply_chat_template(..., tokenize=True)`` return values to ``list[int]``."""
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        if "input_ids" in encoded:
            encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, tuple):
        encoded = list(encoded)
    if isinstance(encoded, list) and len(encoded) == 1 and isinstance(encoded[0], (list, tuple)):
        encoded = list(encoded[0])
    if not isinstance(encoded, list) or not all(isinstance(tok, int) and not isinstance(tok, bool) for tok in encoded):
        raise TypeError(f"Expected list[int] token IDs from tokenizer, got {type(encoded)!r}")
    return encoded


def _guard_not_pre_rendered(prompt: str) -> None:
    if not isinstance(prompt, str):
        raise TypeError(f"Prompt must be str, got {type(prompt)!r}")
    if prompt.startswith("<|im_start|>"):
        raise ValueError("Prompt is already chat-rendered; double templating is forbidden")


def render_qwen4_non_thinking_prompt(tokenizer: Any, prompt: str) -> str:
    """Render Qwen4 non-thinking prompt string and verify the ``</think>`` closing suffix."""
    _guard_not_pre_rendered(prompt)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str):
        raise TypeError(f"Expected str from apply_chat_template(tokenize=False), got {type(rendered)!r}")
    if not rendered.rstrip().endswith("</think>"):
        raise ValueError(
            "Tokenizer did not produce the expected Qwen4 non-thinking '</think>' suffix; "
            f"tail={rendered[-120:]!r}"
        )
    return rendered


def encode_qwen4_prompt_direct(tokenizer: Any, prompt: str) -> list[int]:
    """Encode prompt via Qwen4's canonical ``apply_chat_template(..., tokenize=True)``."""
    _guard_not_pre_rendered(prompt)
    raw = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = extract_token_ids(raw)
    if not ids:
        raise ValueError("apply_chat_template(tokenize=True) returned empty token IDs")
    return ids


def encode_qwen4_prompt_roundtrip(tokenizer: Any, prompt: str) -> list[int]:
    """Encode prompt via ``render_qwen4_non_thinking_prompt`` followed by ``tokenizer.encode``."""
    rendered = render_qwen4_non_thinking_prompt(tokenizer, prompt)
    ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    if not ids:
        raise ValueError("tokenizer.encode(rendered, add_special_tokens=False) returned empty token IDs")
    return ids


def _first_diff_index(a: list[int], b: list[int]) -> int:
    for idx, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return idx
    return min(len(a), len(b))


def compare_prompt_tokenization_modes(
    tokenizer: Any,
    prompts: list[tuple[str, str]],
    *,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Compare ``apply_chat_template(tokenize=True)`` vs ``tokenize=False -> encode()``."""
    total = len(prompts)
    exact_matches = 0
    mismatches: list[dict[str, Any]] = []
    direct_errors: list[dict[str, str]] = []
    roundtrip_errors: list[dict[str, str]] = []

    for label, prompt in prompts:
        direct_ids: list[int] | None = None
        roundtrip_ids: list[int] | None = None
        try:
            direct_ids = encode_qwen4_prompt_direct(tokenizer, prompt)
        except Exception as exc:
            if len(direct_errors) < max_examples:
                direct_errors.append({"id": label, "error": f"{type(exc).__name__}: {exc}"})
        try:
            roundtrip_ids = encode_qwen4_prompt_roundtrip(tokenizer, prompt)
        except Exception as exc:
            if len(roundtrip_errors) < max_examples:
                roundtrip_errors.append({"id": label, "error": f"{type(exc).__name__}: {exc}"})

        if direct_ids is not None and roundtrip_ids is not None:
            if direct_ids == roundtrip_ids:
                exact_matches += 1
            elif len(mismatches) < max_examples:
                diff_at = _first_diff_index(direct_ids, roundtrip_ids)
                mismatches.append(
                    {
                        "id": label,
                        "direct_len": len(direct_ids),
                        "roundtrip_len": len(roundtrip_ids),
                        "first_diff_index": diff_at,
                        "direct_slice": direct_ids[max(0, diff_at - 2) : diff_at + 6],
                        "roundtrip_slice": roundtrip_ids[max(0, diff_at - 2) : diff_at + 6],
                    }
                )

    mismatch_count = total - exact_matches - len(direct_errors) - len(roundtrip_errors)
    mismatch_count = max(mismatch_count, len(mismatches))
    consistent = (
        mismatch_count == 0 and len(direct_errors) == 0 and len(roundtrip_errors) == 0
    )
    recommended_mode = (
        "direct_chat_template"
        if len(direct_errors) == 0
        else "render_then_encode"
    )
    return {
        "checked": total,
        "exact_matches": exact_matches,
        "mismatch_count": mismatch_count,
        "consistent": consistent,
        "direct_error_count": len(direct_errors),
        "roundtrip_error_count": len(roundtrip_errors),
        "recommended_mode": recommended_mode,
        "mismatch_examples": mismatches,
        "direct_errors": direct_errors,
        "roundtrip_errors": roundtrip_errors,
    }


def resolve_prompt_encoding_mode(
    tokenizer: Any,
    requested_mode: str = "auto",
    probe_prompt: str = "Extract medical entities from this test sentence.",
) -> tuple[str, dict[str, Any]]:
    """Verify Qwen4 template behavior and resolve the concrete prompt encoding mode.

    In ``auto`` mode, prefers ``direct_chat_template`` (``apply_chat_template(..., tokenize=True)``)
    because ``Qwen4Tokenizer`` performs anti-injection encoding directly on messages.
    In ``render_then_encode`` mode, fails fast if ``direct_chat_template`` disagrees on the probe.
    """
    if requested_mode not in PROMPT_ENCODING_MODES:
        raise ValueError(
            f"Unsupported prompt_encoding_mode={requested_mode!r}; expected one of {PROMPT_ENCODING_MODES}"
        )

    rendered = render_qwen4_non_thinking_prompt(tokenizer, probe_prompt)
    probe_report = compare_prompt_tokenization_modes(
        tokenizer,
        [("probe", probe_prompt), *ANTI_INJECTION_PROBES],
    )
    probe_report["rendered_tail"] = rendered[-120:]
    probe_report["ends_with_close_think"] = rendered.rstrip().endswith("</think>")

    if requested_mode == "direct_chat_template":
        if probe_report["direct_error_count"] > 0:
            raise RuntimeError(
                f"direct_chat_template failed on probe: {probe_report['direct_errors']}"
            )
        resolved = "direct_chat_template"
    elif requested_mode == "render_then_encode":
        if probe_report["roundtrip_error_count"] > 0:
            raise RuntimeError(
                f"render_then_encode failed on probe: {probe_report['roundtrip_errors']}"
            )
        resolved = "render_then_encode"
    else:
        resolved = probe_report["recommended_mode"]

    return resolved, probe_report


def encode_qwen4_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    *,
    prompt_encoding_mode: str = "direct_chat_template",
    skip_validate: bool = False,
) -> dict[str, Any]:
    """Encode one ``semantic-text-v1`` row for Qwen4-35B-A3B without truncation.

    Mirrors ``agent/semantic/data.py::encode_row`` while supporting Qwen4's canonical
    anti-injection ``apply_chat_template(..., tokenize=True, enable_thinking=False)``.
    """
    if not skip_validate:
        from semantic.data import validate_row

        validate_row(row, require_train=True)

    if prompt_encoding_mode == "direct_chat_template":
        prompt_ids = encode_qwen4_prompt_direct(tokenizer, row["prompt"])
    elif prompt_encoding_mode == "render_then_encode":
        prompt_ids = encode_qwen4_prompt_roundtrip(tokenizer, row["prompt"])
    else:
        raise ValueError(
            f"Concrete prompt_encoding_mode must be 'direct_chat_template' or 'render_then_encode', got {prompt_encoding_mode!r}"
        )

    allow_empty = row["stage"] == "relations" and bool(
        (row.get("metadata") or {}).get("allow_empty_supervision")
    )
    completion = row.get("completion") or ""
    completion_ids = (
        list(tokenizer.encode(completion, add_special_tokens=False)) if completion else []
    )

    eos = getattr(tokenizer, "eos_token_id", None)
    if type(eos) is not int or eos < 0 or eos in completion_ids or (not completion_ids and not allow_empty):
        raise ValueError(
            f"Invalid EOS/completion tokenization for row={row.get('id')!r}: "
            f"eos={eos!r}, completion_len={len(completion_ids)}, allow_empty={allow_empty}"
        )

    completion_ids.append(eos)
    total_len = len(prompt_ids) + len(completion_ids)
    if total_len > max_length:
        raise ValueError(
            f"Untruncated semantic row exceeds max_length ({row.get('id')}): "
            f"{len(prompt_ids)} + {len(completion_ids)} = {total_len} > {max_length}"
        )

    return {
        "input_ids": prompt_ids + completion_ids,
        "labels": [-100] * len(prompt_ids) + completion_ids,
        "attention_mask": [1] * total_len,
        "_choice_counts": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(completion_ids),
            "action_count": row["target_count"],
            "stage": row["stage"],
            "action_count_unit": "semantic_annotation_records",
            "completion_encoding": "literal_semantic_lines_then_eos",
            "prompt_encoding_mode": prompt_encoding_mode,
        },
    }
