"""Standalone Ascend NPU SDPA / FlashAttention compatibility & runtime self-test.

Fixes the historical issues with SJTU's ``npu_flash_attn.py`` patch:
1. No dependency on ``llamafactory`` (works directly with ``transformers``).
2. Handles ``attn_mask=None`` during KV-cache ``generate()`` decoding without crashing.
3. Accepts PyTorch 2.6+ ``enable_gqa`` (and expands K/V when the NPU SDPA kernel rejects it).
4. Runs a tiny deterministic mathematical self-test on the actual NPU device against exact
   eager attention before loading the 8B model, automatically selecting the verified mask mode
   (native bool / float additive mask / inverted bool / eager fallback) so left-padded
   batch generation never silently produces corrupted outputs.
"""
from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

_ORIGINAL_SDPA = None
_PATCH_REPORT: dict[str, Any] | None = None


def _repeat_kv(tensor, n_rep: int):
    if n_rep == 1:
        return tensor
    return tensor.repeat_interleave(n_rep, dim=1)


def _eager_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Exact reference attention used for runtime verification and safe fallback."""
    import torch

    q, k, v = query, key, value
    if enable_gqa and q.shape[1] != k.shape[1]:
        n_rep = q.shape[1] // k.shape[1]
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)
    scale_factor = (1.0 / math.sqrt(q.shape[-1])) if scale is None else scale
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale_factor
    if is_causal:
        q_len, kv_len = q.shape[-2], k.shape[-2]
        causal = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device).tril(diagonal=0)
        scores = scores.masked_fill(~causal, float("-inf"))
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask.to(q.device), float("-inf"))
        else:
            scores = scores + attn_mask.to(device=q.device, dtype=torch.float32)
    weights = torch.softmax(scores, dim=-1)
    # Guard all-masked rows (if any) from producing NaN.
    weights = torch.nan_to_num(weights, nan=0.0)
    return torch.matmul(weights, v.float()).to(q.dtype)


def _bool_to_float_mask(attn_mask, dtype, device):
    import torch

    mask = attn_mask.to(device=device)
    out = torch.zeros(mask.shape, dtype=dtype, device=device)
    return out.masked_fill(~mask, torch.finfo(dtype).min)


def _invoke_sdpa(sdpa_fn, query, key, value, *, attn_mask=None, dropout_p=0.0,
                 is_causal=False, scale=None, enable_gqa=False,
                 bool_mode="native", gqa_mode="native", extra_kwargs=None):
    import torch

    q, k, v = query, key, value
    kwargs = dict(extra_kwargs or {})
    use_enable_gqa = False
    if enable_gqa and q.shape[1] != k.shape[1]:
        if gqa_mode == "native":
            use_enable_gqa = True
        else:
            n_rep = q.shape[1] // k.shape[1]
            k = _repeat_kv(k, n_rep)
            v = _repeat_kv(v, n_rep)

    mask = attn_mask
    if not is_causal and mask is not None and mask.dtype == torch.bool:
        if bool_mode == "bool_to_float":
            mask = _bool_to_float_mask(mask, q.dtype, q.device)
        elif bool_mode == "bool_invert":
            mask = torch.logical_not(mask).to(q.device)
        elif bool_mode == "eager":
            return _eager_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                               is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
        else:
            mask = mask.to(q.device)
    elif not is_causal and mask is not None:
        if mask.is_floating_point() and mask.dtype != q.dtype:
            mask = mask.to(device=q.device, dtype=q.dtype)
        else:
            mask = mask.to(device=q.device)

    call_kwargs = dict(attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
    if use_enable_gqa:
        call_kwargs["enable_gqa"] = True
    return sdpa_fn(q, k, v, **call_kwargs)


def _max_abs_diff(a, b) -> float:
    import torch

    if not torch.isfinite(a).all().item():
        return float("inf")
    return float((a.float() - b.float()).abs().max().item())


def verify_and_patch_npu_sdpa(*, device="npu", dtype=None, tolerance: float = 5e-2, verbose: bool = True) -> dict[str, Any]:
    """Verify Ascend NPU SDPA math at runtime and install a safe wrapper if needed.

    Safe to call multiple times (idempotent; caches the first verified result).
    """
    global _ORIGINAL_SDPA, _PATCH_REPORT
    if _PATCH_REPORT is not None:
        return dict(_PATCH_REPORT)

    import torch

    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        report = {
            "device": str(device),
            "npu_available": False,
            "patched": False,
            "recommended_attn_implementation": "sdpa",
            "reason": "torch.npu is not available",
        }
        return report

    if dtype is None:
        dtype = torch.bfloat16
    if _ORIGINAL_SDPA is None:
        _ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention
    raw_sdpa = _ORIGINAL_SDPA

    gen = torch.Generator(device="cpu").manual_seed(20261129)
    q = torch.randn((2, 4, 6, 64), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn((2, 4, 6, 64), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    v = torch.randn((2, 4, 6, 64), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)

    # Left-padded causal 4D boolean mask (True = attend, False = mask out),
    # matching transformers>=4.53 left-padded batch generation:
    # sample 0: 2 left-pad tokens + 4 real tokens; sample 1: 0 pad + 6 real tokens.
    seq = 6
    causal_tril = torch.tril(torch.ones((seq, seq), dtype=torch.bool))
    bool_mask = torch.zeros((2, 1, seq, seq), dtype=torch.bool)
    bool_mask[0, 0] = causal_tril.clone()
    bool_mask[0, 0, :, :2] = False
    bool_mask[0, 0, :2, :2] = torch.eye(2, dtype=torch.bool)  # avoid all-masked pad rows
    bool_mask[1, 0] = causal_tril.clone()
    bool_mask = bool_mask.to(device=device)
    float_mask = _bool_to_float_mask(bool_mask, dtype, device)

    # Single-token KV-cache decode tensors (q_len=1, kv_len=6)
    q_dec = q[:, :, -1:, :].contiguous()

    # GQA tensors (4 Q heads, 2 KV heads)
    k_gqa = k[:, :2, :, :].contiguous()
    v_gqa = v[:, :2, :, :].contiguous()

    checks: dict[str, Any] = {}
    with torch.inference_mode():
        # 1. Causal prefill (attn_mask=None, is_causal=True)
        ref_causal = _eager_sdpa(q, k, v, is_causal=True)
        try:
            out_causal = raw_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
            err_causal = _max_abs_diff(out_causal, ref_causal)
            checks["causal_prefill"] = {"ok": err_causal <= tolerance, "max_err": err_causal}
        except Exception as exc:
            checks["causal_prefill"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 2. Decode step (attn_mask=None, is_causal=False, q_len=1)
        ref_dec = _eager_sdpa(q_dec, k, v, is_causal=False)
        try:
            out_dec = raw_sdpa(q_dec, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
            err_dec = _max_abs_diff(out_dec, ref_dec)
            checks["kv_decode_no_mask"] = {"ok": err_dec <= tolerance, "max_err": err_dec}
        except Exception as exc:
            checks["kv_decode_no_mask"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 3. Float 4D left-padded mask
        ref_masked = _eager_sdpa(q, k, v, attn_mask=bool_mask, is_causal=False)
        try:
            out_float = raw_sdpa(q, k, v, attn_mask=float_mask, dropout_p=0.0, is_causal=False)
            err_float = _max_abs_diff(out_float[:, :, 2:, :], ref_masked[:, :, 2:, :])
            checks["float_mask"] = {"ok": err_float <= tolerance, "max_err": err_float}
        except Exception as exc:
            checks["float_mask"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        # 4. Bool 4D left-padded mask: probe native -> bool_to_float -> bool_invert
        bool_mode = "eager"
        bool_probes: dict[str, Any] = {}
        for candidate in ("native", "bool_to_float", "bool_invert"):
            try:
                out_bool = _invoke_sdpa(
                    raw_sdpa, q, k, v, attn_mask=bool_mask, is_causal=False,
                    bool_mode=candidate, gqa_mode="repeat_kv",
                )
                err_bool = _max_abs_diff(out_bool[:, :, 2:, :], ref_masked[:, :, 2:, :])
                ok = err_bool <= tolerance
                bool_probes[candidate] = {"ok": ok, "max_err": err_bool}
                if ok and bool_mode == "eager":
                    bool_mode = candidate
            except Exception as exc:
                bool_probes[candidate] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        checks["bool_mask_probes"] = bool_probes

        # 5. GQA support (enable_gqa=True)
        ref_gqa = _eager_sdpa(q, k_gqa, v_gqa, is_causal=True, enable_gqa=True)
        gqa_mode = "repeat_kv"
        try:
            out_gqa = raw_sdpa(q, k_gqa, v_gqa, attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=True)
            err_gqa = _max_abs_diff(out_gqa, ref_gqa)
            if err_gqa <= tolerance:
                gqa_mode = "native"
                checks["gqa_native"] = {"ok": True, "max_err": err_gqa}
            else:
                checks["gqa_native"] = {"ok": False, "max_err": err_gqa}
        except Exception as exc:
            checks["gqa_native"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    sdpa_core_ok = (
        checks["causal_prefill"].get("ok", False)
        and checks["kv_decode_no_mask"].get("ok", False)
        and (checks["float_mask"].get("ok", False) or bool_mode in ("native", "bool_to_float", "bool_invert"))
    )
    need_wrapper = sdpa_core_ok and (bool_mode != "native" or gqa_mode != "native")

    if sdpa_core_ok:
        if need_wrapper:
            selected_bool_mode = bool_mode
            selected_gqa_mode = gqa_mode

            def _npu_safe_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                               is_causal=False, scale=None, enable_gqa=False, **kwargs):
                if getattr(query.device, "type", None) != "npu":
                    call_kwargs = dict(attn_mask=attn_mask, dropout_p=dropout_p,
                                       is_causal=is_causal, scale=scale, **kwargs)
                    if enable_gqa:
                        call_kwargs["enable_gqa"] = True
                    return raw_sdpa(query, key, value, **call_kwargs)
                return _invoke_sdpa(
                    raw_sdpa, query, key, value,
                    attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                    bool_mode=selected_bool_mode, gqa_mode=selected_gqa_mode,
                    extra_kwargs=kwargs,
                )

            torch.nn.functional.scaled_dot_product_attention = _npu_safe_sdpa
        recommended = "sdpa"
    else:
        recommended = "eager"

    report = {
        "device": str(device),
        "dtype": str(dtype),
        "npu_available": True,
        "patched": bool(need_wrapper),
        "bool_mask_mode": bool_mode,
        "gqa_mode": gqa_mode,
        "recommended_attn_implementation": recommended,
        "checks": checks,
    }
    _PATCH_REPORT = report
    msg = (
        f"[npu_flash_attn] NPU SDPA self-test: recommended={recommended}, "
        f"patched={need_wrapper}, bool_mode={bool_mode}, gqa_mode={gqa_mode}"
    )
    logger.info(msg)
    if verbose:
        print(msg, flush=True)
    return dict(report)


def patch_npu_flash_attn(*, device="npu", dtype=None, verbose: bool = True) -> dict[str, Any]:
    """Backwards-compatible entry point for patching Ascend NPU SDPA."""
    return verify_and_patch_npu_sdpa(device=device, dtype=dtype, verbose=verbose)
