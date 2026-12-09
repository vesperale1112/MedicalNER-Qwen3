#!/usr/bin/env python3
"""Fast server-side preflight check for Qwen4-35B-A3B on 4x/8x Ascend 910B before training.

Verifies (without loading the 105.84 GB BF16 model weights):
1. Python (>=3.11), PyTorch, torch_npu, transformers (>=5.26 / qwen4_moe classes), peft,
   accelerate, deepspeed, safetensors, tokenizers, tiktoken, and NPU device count / HBM memory.
2. Live NPU probes:
   - ``modeling_qwen4_moe`` Gated DeltaNet discovery, numerical self-test & speed benchmark
     (upstream vs block-recursive NPU solver).
   - ``torch._grouped_mm`` / ``F.grouped_mm`` availability probe on NPU (so you know before
     training whether ``--experts-implementation eager`` is needed).
3. Base model directory, ``config.json`` metadata (``qwen4_moe``, 30 GDN + 10 QSA layers,
   256 routed experts top-8, PLE ``split_ngram_parts=128``, Hyper-Connection, ``vocab_size=248320``),
   and ``model.safetensors.index.json`` component tensor breakdown (language_model / visual / mtp / PLE).
4. Custom ``Qwen4Tokenizer`` (``trust_remote_code=True``), EOS (``248046``) vs PAD (``248044``)
   vs ``text_config.eos_token_id`` (``248044``), non-thinking ``</think>`` suffix, AND strict
   anti-injection consistency check between ``apply_chat_template(..., tokenize=True)`` and
   ``tokenizer.encode(apply_chat_template(..., tokenize=False), add_special_tokens=False)``
   across synthetic probes AND ALL 16,299 entity + 15,328 relation rows.
5. ``STAGE_RELEASE.json``, LF-normalized ``ontology.json`` SHA256, all 4 JSONL SHA256s, and
   exact Qwen4 tokenizer length / EOS audit (``<= 5600``, ``eos_in_completion == 0``), writing
   ``preflight_report.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
AGENT_DIR = REPO_ROOT / "agent"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from npu_gated_delta_rule_qwen4 import (
    discover_qwen4_gdn_module,
    verify_npu_gated_delta_rule_qwen4,
)
from qwen4_encoding import (
    ANTI_INJECTION_PROBES,
    compare_prompt_tokenization_modes,
    encode_qwen4_prompt_direct,
    encode_qwen4_prompt_roundtrip,
    render_qwen4_non_thinking_prompt,
)
from train_qwen4_npu import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DATA_DIR,
    _safe_base_input_digest,
    normalized_lf_sha256,
    sha256_file,
    write_json,
)


def _quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "min": ordered[0],
        "p50": ordered[int((n - 1) * 0.50)],
        "p90": ordered[int((n - 1) * 0.90)],
        "p95": ordered[int((n - 1) * 0.95)],
        "p99": ordered[int((n - 1) * 0.99)],
        "max": ordered[-1],
    }


def _probe_grouped_mm(torch_module: Any, device: str) -> dict[str, Any]:
    """Check whether ``torch._grouped_mm`` / ``F.grouped_mm`` works on the target device."""
    fn = getattr(torch_module.nn.functional, "grouped_mm", None) or getattr(
        torch_module, "_grouped_mm", None
    )
    if fn is None:
        return {"available": False, "recommended_experts_impl": "eager", "reason": "op_not_in_torch"}
    try:
        a = torch_module.randn((8, 16), dtype=torch_module.bfloat16, device=device)
        b = torch_module.randn((2, 16, 16), dtype=torch_module.bfloat16, device=device)
        offs = torch_module.tensor([4, 8], dtype=torch_module.int32, device=device)
        out = fn(a, b, offs=offs)
        ok = tuple(out.shape) == (8, 16) and bool(torch_module.isfinite(out).all().item())
        return {
            "available": ok,
            "callable": getattr(fn, "__name__", str(fn)),
            "recommended_experts_impl": "grouped_mm" if ok else "eager",
        }
    except Exception as exc:
        return {
            "available": False,
            "callable": getattr(fn, "__name__", str(fn)),
            "recommended_experts_impl": "eager",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _check_environment(*, skip_npu_op_probes: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_ge_3_11": sys.version_info >= (3, 11),
        "packages": {},
        "qwen4_moe_import_ok": False,
        "qwen4_moe_classes": {},
        "qwen4_moe_decoder_layer_classes": [],
        "gdn_discovery": {},
        "gdn_npu_probe": None,
        "grouped_mm_probe": None,
        "npu": {"available": False, "device_count": 0, "devices": []},
        "cuda": {"available": False, "device_count": 0},
    }
    for pkg in (
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "deepspeed",
        "safetensors",
        "tokenizers",
        "tiktoken",
    ):
        try:
            report["packages"][pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][pkg] = None

    npu_ver = None
    for name in ("torch-npu", "torch_npu"):
        try:
            npu_ver = importlib.metadata.version(name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    report["packages"]["torch_npu"] = npu_ver

    try:
        import transformers

        has_causal = hasattr(transformers, "Qwen4MoeForCausalLM")
        has_cond = hasattr(transformers, "Qwen4MoeForConditionalGeneration")
        report["qwen4_moe_classes"] = {
            "Qwen4MoeForCausalLM": has_causal,
            "Qwen4MoeForConditionalGeneration": has_cond,
        }
        report["qwen4_moe_import_ok"] = bool(has_causal or has_cond)
    except Exception as exc:
        report["qwen4_moe_import_error"] = f"{type(exc).__name__}: {exc}"

    mod_gdn, gdn_info = discover_qwen4_gdn_module()
    report["gdn_discovery"] = gdn_info
    if mod_gdn is not None:
        report["qwen4_moe_decoder_layer_classes"] = sorted(
            name
            for name in dir(mod_gdn)
            if name.endswith("DecoderLayer") and isinstance(getattr(mod_gdn, name, None), type)
        )

    try:
        import torch

        try:
            import torch_npu  # noqa: F401
        except Exception as exc:
            report["npu"]["import_error"] = f"{type(exc).__name__}: {exc}"

        probe_device: str | None = None
        if hasattr(torch, "npu") and torch.npu.is_available():
            count = int(torch.npu.device_count())
            devices = []
            for idx in range(count):
                dev_info: dict[str, Any] = {"index": idx}
                try:
                    props = torch.npu.get_device_properties(idx)
                    dev_info["name"] = getattr(props, "name", str(props))
                    total_mem = getattr(props, "total_memory", None)
                    if total_mem is not None:
                        dev_info["total_memory_gb"] = round(total_mem / (1024**3), 2)
                except Exception:
                    pass
                try:
                    free_b, total_b = torch.npu.mem_get_info(idx)
                    dev_info["free_memory_gb"] = round(free_b / (1024**3), 2)
                    dev_info["total_memory_gb"] = round(total_b / (1024**3), 2)
                except Exception:
                    pass
                devices.append(dev_info)
            report["npu"] = {"available": True, "device_count": count, "devices": devices}
            probe_device = "npu:0"

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            report["cuda"] = {
                "available": True,
                "device_count": int(torch.cuda.device_count()),
            }
            if probe_device is None:
                probe_device = "cuda:0"

        if probe_device is not None and not skip_npu_op_probes:
            if probe_device.startswith("npu"):
                torch.npu.set_device(0)
            if gdn_info.get("found_callable"):
                report["gdn_npu_probe"] = verify_npu_gated_delta_rule_qwen4(
                    device=probe_device,
                    verbose=True,
                )
            report["grouped_mm_probe"] = _probe_grouped_mm(torch, probe_device)
    except Exception as exc:
        report["torch_import_error"] = f"{type(exc).__name__}: {exc}"

    return report


def _summarize_safetensors_index(base_model: Path) -> dict[str, Any]:
    index_path = base_model / "model.safetensors.index.json"
    safetensors_files = sorted(p.name for p in base_model.glob("*.safetensors"))
    total_weight_gb = round(
        sum((base_model / name).stat().st_size for name in safetensors_files) / (1024**3), 2
    )
    summary: dict[str, Any] = {
        "safetensors_shards": len(safetensors_files),
        "safetensors_total_gb": total_weight_gb,
        "index_present": index_path.is_file(),
    }
    if not index_path.is_file():
        return summary

    idx_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_data.get("weight_map") or {}
    buckets: Counter[str] = Counter()
    ngram_shards = 0
    for key in weight_map:
        if "ngram_embedding" in key or ".ple." in key or "per_layer_token_embd" in key:
            ngram_shards += 1
        if key.startswith("model.language_model."):
            buckets["model.language_model"] += 1
        elif key.startswith("model.visual.") or key.startswith("visual."):
            buckets["model.visual"] += 1
        elif key.startswith("mtp."):
            buckets["mtp"] += 1
        elif key == "lm_head.weight":
            buckets["lm_head"] += 1
        else:
            buckets["other"] += 1

    total_meta_bytes = (idx_data.get("metadata") or {}).get("total_size")
    summary.update(
        {
            "total_tensors": len(weight_map),
            "tensor_buckets": dict(buckets),
            "ple_ngram_tensor_count": ngram_shards,
            "metadata_total_gb": round(total_meta_bytes / (1024**3), 2) if isinstance(total_meta_bytes, int) else None,
        }
    )
    return summary


def _check_model_and_tokenizer(base_model: Path, *, trust_remote_code: bool = True) -> tuple[dict[str, Any], Any]:
    from transformers import AutoConfig, AutoTokenizer

    if not base_model.is_dir() or not (base_model / "config.json").is_file():
        raise FileNotFoundError(f"Base model directory missing config.json: {base_model}")

    cfg = AutoConfig.from_pretrained(
        str(base_model),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    layer_type_counts = dict(Counter(layer_types)) if isinstance(layer_types, (list, tuple)) else None

    tokenizer = AutoTokenizer.from_pretrained(
        str(base_model),
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    template_check: dict[str, Any] = {"ok": False}
    try:
        rendered = render_qwen4_non_thinking_prompt(
            tokenizer, "Extract medical entities from this test sentence."
        )
        probe_cmp = compare_prompt_tokenization_modes(
            tokenizer,
            list(ANTI_INJECTION_PROBES),
        )
        template_check = {
            "ok": True,
            "ends_with_close_think": rendered.rstrip().endswith("</think>"),
            "rendered_tail": rendered[-120:],
            "anti_injection_probe": probe_cmp,
        }
    except Exception as exc:
        raw_rendered = None
        try:
            raw_rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": "Extract medical entities from this test sentence."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception as inner_exc:
            raw_rendered = f"<apply_chat_template failed: {type(inner_exc).__name__}: {inner_exc}>"
        template_check = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "raw_rendered_tail": str(raw_rendered)[-200:],
        }

    index_summary = _summarize_safetensors_index(base_model)
    text_cfg_eos = getattr(text_cfg, "eos_token_id", None)
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    tok_pad = getattr(tokenizer, "pad_token_id", None)

    info = {
        "base_model": str(base_model),
        "base_input_sha256": _safe_base_input_digest(base_model),
        "model_type": getattr(cfg, "model_type", None),
        "text_model_type": getattr(text_cfg, "model_type", None),
        "architectures": list(getattr(cfg, "architectures", None) or []),
        "num_hidden_layers": getattr(text_cfg, "num_hidden_layers", None),
        "hidden_size": getattr(text_cfg, "hidden_size", None),
        "head_dim": getattr(text_cfg, "head_dim", None),
        "num_attention_heads": getattr(text_cfg, "num_attention_heads", None),
        "num_key_value_heads": getattr(text_cfg, "num_key_value_heads", None),
        "num_experts": getattr(text_cfg, "num_experts", None),
        "num_experts_per_tok": getattr(text_cfg, "num_experts_per_tok", None),
        "ple_layer_ids": getattr(text_cfg, "ple_layer_ids", None),
        "split_ngram_parts": getattr(text_cfg, "split_ngram_parts", None),
        "hc_count": getattr(text_cfg, "hc_count", None),
        "vocab_size": getattr(text_cfg, "vocab_size", None),
        "max_position_embeddings": getattr(text_cfg, "max_position_embeddings", None),
        "layer_type_counts": layer_type_counts,
        "weights": index_summary,
        "tokenizer_class": type(tokenizer).__name__,
        "eos_token": getattr(tokenizer, "eos_token", None),
        "eos_token_id": tok_eos,
        "pad_token": getattr(tokenizer, "pad_token", None),
        "pad_token_id": tok_pad,
        "eos_distinct_from_pad": (tok_eos != tok_pad),
        "text_config_eos_token_id": text_cfg_eos,
        "text_config_pad_token_id": getattr(text_cfg, "pad_token_id", None),
        "text_config_eos_differs_from_tokenizer_eos": (text_cfg_eos != tok_eos),
        "chat_template_check": template_check,
    }
    return info, tokenizer


def _audit_jsonl_tokens_qwen4(
    jsonl_path: Path,
    tokenizer: Any,
    *,
    stage: str,
    max_length: int,
    check_roundtrip_consistency: bool = True,
) -> dict[str, Any]:
    """Audit ALL rows using canonical ``apply_chat_template(..., tokenize=True)`` and check roundtrip parity."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if type(eos_id) is not int or eos_id < 0:
        raise ValueError(f"Tokenizer has invalid eos_token_id: {eos_id!r}")

    t0 = time.time()
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_lens: list[int] = []
    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    over_budget: list[dict[str, Any]] = []
    eos_in_completion: list[str] = []
    pad_in_completion: list[str] = []
    empty_violations: list[str] = []
    roundtrip_mismatches: list[dict[str, Any]] = []
    roundtrip_mismatch_count = 0

    for row in rows:
        row_id = str(row.get("id"))
        prompt = row["prompt"]
        completion = row["completion"] or ""
        allow_empty = stage == "relations" and bool(
            (row.get("metadata") or {}).get("allow_empty_supervision")
        )

        direct_p_ids = encode_qwen4_prompt_direct(tokenizer, prompt)
        if check_roundtrip_consistency:
            rt_p_ids = encode_qwen4_prompt_roundtrip(tokenizer, prompt)
            if direct_p_ids != rt_p_ids:
                roundtrip_mismatch_count += 1
                if len(roundtrip_mismatches) < 10:
                    roundtrip_mismatches.append(
                        {
                            "id": row_id,
                            "direct_len": len(direct_p_ids),
                            "roundtrip_len": len(rt_p_ids),
                        }
                    )

        c_ids = list(tokenizer.encode(completion, add_special_tokens=False)) if completion else []
        if eos_id in c_ids:
            eos_in_completion.append(row_id)
        if type(pad_id) is int and pad_id != eos_id and pad_id in c_ids:
            pad_in_completion.append(row_id)
        if not c_ids and not allow_empty:
            empty_violations.append(row_id)

        p_len = len(direct_p_ids)
        c_len = len(c_ids) + 1  # +1 for appended EOS (<|im_end|>)
        t_len = p_len + c_len
        prompt_lens.append(p_len)
        completion_lens.append(c_len)
        total_lens.append(t_len)
        if t_len > max_length:
            over_budget.append(
                {
                    "id": row_id,
                    "total_tokens": t_len,
                    "prompt_tokens": p_len,
                    "completion_tokens": c_len,
                }
            )

    return {
        "file": str(jsonl_path),
        "stage": stage,
        "rows": len(rows),
        "max_length_budget": max_length,
        "prompt_encoding_audited": "direct_chat_template",
        "passed": (
            len(over_budget) == 0
            and len(eos_in_completion) == 0
            and len(empty_violations) == 0
        ),
        "total_tokens_one_pass": sum(total_lens),
        "total_length_quantiles": _quantiles(total_lens),
        "prompt_length_quantiles": _quantiles(prompt_lens),
        "completion_length_quantiles": _quantiles(completion_lens),
        "over_budget_count": len(over_budget),
        "over_budget_examples": over_budget[:20],
        "eos_in_completion_count": len(eos_in_completion),
        "eos_in_completion_examples": eos_in_completion[:20],
        "pad_in_completion_count": len(pad_in_completion),
        "pad_in_completion_examples": pad_in_completion[:20],
        "empty_completion_violation_count": len(empty_violations),
        "empty_completion_violation_examples": empty_violations[:20],
        "roundtrip_consistency_checked": check_roundtrip_consistency,
        "roundtrip_vs_direct_mismatch_count": roundtrip_mismatch_count,
        "roundtrip_vs_direct_mismatch_examples": roundtrip_mismatches,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--require-npu-count", type=int, default=0)
    parser.add_argument(
        "--report-json",
        default="outputs/qwen4_35b_schema1115_two_stage/preflight_report.json",
    )
    parser.add_argument("--skip-token-audit", action="store_true")
    parser.add_argument("--skip-roundtrip-check", action="store_true")
    parser.add_argument("--skip-npu-op-probes", action="store_true")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    started = time.time()
    errors: list[str] = []
    warnings: list[str] = []

    print("=== 1. ENVIRONMENT, NPU & QWEN4 OP PROBES ===", flush=True)
    env_report = _check_environment(skip_npu_op_probes=args.skip_npu_op_probes)
    print(json.dumps(env_report, ensure_ascii=False, indent=2), flush=True)
    if not env_report.get("python_ge_3_11"):
        errors.append(f"Python >= 3.11 is required for Qwen4 / transformers>=5.26, got {env_report['python']}")
    if not env_report.get("qwen4_moe_import_ok"):
        errors.append(
            "Neither Qwen4MoeForCausalLM nor Qwen4MoeForConditionalGeneration is importable from transformers"
        )
    if not env_report["packages"].get("tiktoken"):
        errors.append("tiktoken is not installed (required by Qwen4Tokenizer)")
    if args.require_npu_count > 0:
        actual_npus = int(env_report["npu"].get("device_count", 0))
        if actual_npus < args.require_npu_count:
            errors.append(
                f"Expected >= {args.require_npu_count} Ascend NPUs, found {actual_npus}"
            )
    gmm = env_report.get("grouped_mm_probe") or {}
    if gmm and not gmm.get("available"):
        warnings.append(
            "torch._grouped_mm unavailable on NPU; pass --experts-implementation eager if MoE defaults to grouped_mm"
        )

    print("\n=== 2. BASE MODEL, WEIGHT INDEX & ANTI-INJECTION TOKENIZER CHECK ===", flush=True)
    base_model_path = Path(args.base_model)
    model_report: dict[str, Any] = {}
    tokenizer = None
    try:
        model_report, tokenizer = _check_model_and_tokenizer(
            base_model_path, trust_remote_code=args.trust_remote_code
        )
        print(json.dumps(model_report, ensure_ascii=False, indent=2), flush=True)
        if not model_report["chat_template_check"].get("ok"):
            errors.append(
                "Chat template check failed (expected </think> suffix): "
                + str(model_report["chat_template_check"])
            )
        else:
            probe = model_report["chat_template_check"].get("anti_injection_probe") or {}
            if probe.get("mismatch_count", 0) > 0:
                warnings.append(
                    f"Anti-injection probe detected {probe['mismatch_count']} mismatch(es) between "
                    "apply_chat_template(tokenize=True) and tokenize=False -> encode(); "
                    "trainer will use canonical direct_chat_template mode."
                )
        if model_report.get("text_config_eos_differs_from_tokenizer_eos"):
            warnings.append(
                f"text_config.eos_token_id ({model_report.get('text_config_eos_token_id')}) differs "
                f"from tokenizer.eos_token_id ({model_report.get('eos_token_id')}); "
                "training supervises tokenizer.eos_token_id (<|im_end|>) and syncs pad_token_id."
            )
    except Exception as exc:
        model_report = {"error": f"{type(exc).__name__}: {exc}", "base_model": str(base_model_path)}
        errors.append(f"Base model/tokenizer load failed: {exc}")
        print(json.dumps(model_report, ensure_ascii=False, indent=2), flush=True)

    print("\n=== 3. STAGE_RELEASE.json, ONTOLOGY & SHA256 CHECK ===", flush=True)
    data_dir = Path(args.data_dir)
    release_path = data_dir / "STAGE_RELEASE.json"
    data_report: dict[str, Any] = {"data_dir": str(data_dir), "files": {}}
    release_manifest = None
    if not release_path.is_file():
        errors.append(f"Missing STAGE_RELEASE.json at {release_path}")
    else:
        release_manifest = json.loads(release_path.read_text(encoding="utf-8"))
        ontology_path = AGENT_DIR / "kg_agent" / "ontology.json"
        local_ont_sha = normalized_lf_sha256(ontology_path)
        release_ont_sha = release_manifest.get("ontology_sha256")
        ont_ok = local_ont_sha == release_ont_sha
        data_report["ontology_sha256_local_lf"] = local_ont_sha
        data_report["ontology_sha256_release"] = release_ont_sha
        data_report["ontology_sha256_match"] = ont_ok
        data_report["cutoff_len"] = release_manifest.get("cutoff_len")
        if not ont_ok:
            errors.append(
                f"LF-normalized ontology.json SHA256 mismatch: local={local_ont_sha} vs release={release_ont_sha}"
            )
        for stage in ("entities", "relations"):
            item = release_manifest["stages"][stage]
            for file_key, sha_key in (("file", "sha256"), ("smoke_file", "smoke_sha256")):
                fpath = data_dir / item[file_key]
                expected_sha = item[sha_key]
                if not fpath.is_file():
                    data_report["files"][item[file_key]] = {"exists": False, "expected_sha256": expected_sha}
                    errors.append(f"Missing data file: {fpath}")
                else:
                    actual_sha = sha256_file(fpath)
                    ok = actual_sha == expected_sha
                    data_report["files"][item[file_key]] = {
                        "exists": True,
                        "sha256_match": ok,
                        "actual_sha256": actual_sha,
                        "expected_sha256": expected_sha,
                        "size_mb": round(fpath.stat().st_size / (1024**2), 2),
                    }
                    if not ok:
                        errors.append(
                            f"SHA256 mismatch for {fpath}: actual={actual_sha}, expected={expected_sha}"
                        )
    print(json.dumps(data_report, ensure_ascii=False, indent=2), flush=True)

    token_audit: dict[str, Any] = {}
    if not args.skip_token_audit and tokenizer is not None and release_manifest is not None:
        cutoff = args.max_length if args.max_length is not None else int(release_manifest.get("cutoff_len", 5600))
        print(f"\n=== 4. EXACT QWEN4 TOKENIZER LENGTH & ANTI-INJECTION PARITY AUDIT (cutoff={cutoff}) ===", flush=True)
        for stage in ("entities", "relations"):
            item = release_manifest["stages"][stage]
            for label, file_key in ((stage, "file"), (f"smoke_{stage}", "smoke_file")):
                fpath = data_dir / item[file_key]
                if not fpath.is_file():
                    continue
                audit = _audit_jsonl_tokens_qwen4(
                    fpath,
                    tokenizer,
                    stage=stage,
                    max_length=cutoff,
                    check_roundtrip_consistency=(not args.skip_roundtrip_check),
                )
                token_audit[label] = audit
                q = audit["total_length_quantiles"]
                print(
                    f"  {label:16s}: rows={audit['rows']:5d} max={q.get('max', 0):4d}/{cutoff} "
                    f"p99={q.get('p99', 0):4d} p50={q.get('p50', 0):4d} "
                    f"over={audit['over_budget_count']} eos_in_tgt={audit['eos_in_completion_count']} "
                    f"rt_mismatch={audit['roundtrip_vs_direct_mismatch_count']} "
                    f"passed={audit['passed']} ({audit['elapsed_seconds']}s)",
                    flush=True,
                )
                if audit["roundtrip_vs_direct_mismatch_count"] > 0:
                    warnings.append(
                        f"{label}: {audit['roundtrip_vs_direct_mismatch_count']} row(s) differ between "
                        "apply_chat_template(tokenize=True) and tokenize=False -> encode(); "
                        "direct_chat_template mode is required."
                    )
                if not audit["passed"]:
                    errors.append(
                        f"Token audit failed for {label}: over_budget={audit['over_budget_count']}, "
                        f"eos_in_completion={audit['eos_in_completion_count']}, "
                        f"empty_violations={audit['empty_completion_violation_count']}"
                    )

    full_report = {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "elapsed_seconds": round(time.time() - started, 2),
        "environment": env_report,
        "model": model_report,
        "data": data_report,
        "token_audit": token_audit,
    }
    report_path = Path(args.report_json)
    write_json(report_path, full_report, rank=0)
    print(f"\nPreflight report written to: {report_path}", flush=True)
    if warnings:
        print("\nPREFLIGHT WARNINGS:", flush=True)
        for warn in warnings:
            print(f"  - {warn}", flush=True)
    if errors:
        print("\nPREFLIGHT FAILED:", flush=True)
        for err in errors:
            print(f"  - {err}", flush=True)
        sys.exit(1)
    print("\nALL QWEN4-35B-A3B PREFLIGHT CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
