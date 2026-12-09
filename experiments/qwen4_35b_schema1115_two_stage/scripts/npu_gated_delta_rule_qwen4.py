"""NPU-native block-recursive unit-lower-triangular solver for Qwen4-MoE Gated DeltaNet.

Why this exists:
    Qwen4-35B-A3B has 40 decoder layers, 30 of which (75%) are ``linear_attention``
    (Gated DeltaNet) layers implemented in ``transformers.models.qwen4_moe.modeling_qwen4_moe``.
    Without CUDA-only ``flash-linear-attention``, HuggingFace's PyTorch fallback
    ``torch_chunk_gated_delta_rule`` may invoke ``torch.linalg.solve_triangular`` twice per
    linear-attention layer; on Ascend NPU, if ``solve_triangular`` falls back to CPU (or is
    slower than batched AICore matmuls), 30 layers of fwd+bwd bottleneck the entire step.

Safety & auto-adaptation for CANN 9.1.0 / torch_npu 2.10 / transformers >= 5.26:
    - Dynamically locates ``transformers.models.qwen4_moe.modeling_qwen4_moe`` (never hardcodes
      ``modeling_qwen3_5``).
    - Introspects the live ``torch_chunk_gated_delta_rule`` signature before patching.
    - Runs an exact forward + backward numerical self-test against the live HuggingFace
      reference on the actual NPU device (and times both implementations).
    - In ``mode="auto"`` (default), patches ONLY if the live reference matches mathematically
      within tolerance (and if the NPU block-recursive version is faster or avoids CPU fallback);
      if upstream changed the GDN math/signature, it cleanly refuses to apply a mismatched patch
      instead of silently corrupting gradients.
"""
from __future__ import annotations

import importlib
import inspect
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_ORIGINAL_DELTA_RULES: dict[str, Any] = {}
_PATCH_REPORT: dict[str, Any] | None = None

CANDIDATE_GDN_MODULES: tuple[str, ...] = (
    "transformers.models.qwen4_moe.modeling_qwen4_moe",
    "transformers.models.qwen4.modeling_qwen4",
)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def invert_unit_lower_triangular_block(ut_system: Any) -> Any:
    """Invert ``L = I + tril(ut_system, -1)`` via bottom-up 2x2 block recursion on device.

    Uses purely batched ``torch.matmul`` / ``torch.cat`` / ``torch.diagonal`` (100% NPU AICore
    native, differentiable in autograd, zero intermediate growth even on all-ones matrices).
    """
    import torch

    cs = int(ut_system.shape[-1])
    if cs != int(ut_system.shape[-2]):
        raise ValueError(f"Expected square matrix, got shape {tuple(ut_system.shape)}")
    if cs == 1:
        return torch.ones_like(ut_system)
    if not _is_power_of_two(cs):
        eye = torch.eye(cs, dtype=ut_system.dtype, device=ut_system.device)
        eye = eye.expand(*ut_system.shape[:-2], cs, cs)
        return torch.linalg.solve_triangular(ut_system, eye, upper=False, unitriangular=True)

    batch_shape = ut_system.shape[:-2]
    m = cs // 2
    L_pair = ut_system.reshape(*batch_shape, m, 2, m, 2)
    L21_1 = torch.diagonal(L_pair, dim1=-4, dim2=-2)[..., 1, 0, :]
    ones = torch.ones_like(L21_1)
    zeros = torch.zeros_like(L21_1)
    top = torch.stack((ones, zeros), dim=-1)
    bot = torch.stack((-L21_1, ones), dim=-1)
    inv_blocks = torch.stack((top, bot), dim=-2)

    b = 2
    while b < cs:
        m = cs // (2 * b)
        pairs = inv_blocks.reshape(*batch_shape, m, 2, b, b)
        i11 = pairs[..., 0, :, :]
        i22 = pairs[..., 1, :, :]

        L_grid = ut_system.reshape(*batch_shape, m, 2, b, m, 2, b)
        L_diag = torch.diagonal(L_grid, dim1=-6, dim2=-3)
        l21 = L_diag[..., 1, :, 0, :, :].movedim(-1, -3)

        off = -torch.matmul(i22, torch.matmul(l21, i11))
        zero_blk = torch.zeros_like(i11)
        row_top = torch.cat((i11, zero_blk), dim=-1)
        row_bot = torch.cat((off, i22), dim=-1)
        inv_blocks = torch.cat((row_top, row_bot), dim=-2)
        b *= 2

    return inv_blocks.squeeze(-3)


def solve_unit_lower_triangular_npu(ut_system: Any, rhs1: Any, rhs2: Any) -> tuple[Any, Any]:
    """Solve ``L @ X1 = rhs1`` and ``L @ X2 = rhs2`` for unit lower-triangular ``L`` on device."""
    import torch

    inv = invert_unit_lower_triangular_block(ut_system)
    d1 = rhs1.shape[-1]
    combined = torch.matmul(inv, torch.cat((rhs1, rhs2), dim=-1))
    return combined[..., :d1], combined[..., d1:]


def npu_chunk_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    chunk_size: int = 64,
    initial_state: Any | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any | None]:
    """Drop-in NPU-native chunked Gated DeltaNet rule using block-recursive triangular solve."""
    import torch
    import torch.nn.functional as F

    del kwargs
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)

    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values, k_cumdecay = solve_unit_lower_triangular_npu(ut_system, v_beta, decayed_k_beta)

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    out_chunks = []
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        out_chunks.append(inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new)
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new

    core_attn_out = torch.stack(out_chunks, dim=2)
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def discover_qwen4_gdn_module(
    module_names: tuple[str, ...] = CANDIDATE_GDN_MODULES,
) -> tuple[Any | None, dict[str, Any]]:
    """Locate the live Qwen4 modeling module and inspect its Gated DeltaNet function."""
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "torch_chunk_gated_delta_rule", None)
        if not callable(fn):
            fn = getattr(mod, "chunk_gated_delta_rule", None)
        if not callable(fn):
            return mod, {
                "found_module": mod_name,
                "found_callable": False,
                "reason": "neither torch_chunk_gated_delta_rule nor chunk_gated_delta_rule found",
            }
        sig = str(inspect.signature(fn))
        uses_solve_triangular = False
        try:
            src = inspect.getsource(fn)
            uses_solve_triangular = "solve_triangular" in src
        except Exception:
            pass
        return mod, {
            "found_module": mod_name,
            "found_callable": True,
            "callable_name": getattr(fn, "__name__", "unknown"),
            "signature": sig,
            "source_mentions_solve_triangular": uses_solve_triangular,
            "has_torch_chunk_gated_delta_rule": callable(getattr(mod, "torch_chunk_gated_delta_rule", None)),
            "has_chunk_gated_delta_rule": callable(getattr(mod, "chunk_gated_delta_rule", None)),
        }
    return None, {
        "found_module": None,
        "found_callable": False,
        "reason": f"none of {list(module_names)} could be imported",
    }


def _sync_device(torch_module: Any, device: str) -> None:
    if device.startswith("npu") and hasattr(torch_module, "npu"):
        torch_module.npu.synchronize()
    elif device.startswith("cuda") and hasattr(torch_module, "cuda"):
        torch_module.cuda.synchronize()


def verify_npu_gated_delta_rule_qwen4(
    *,
    device: str = "npu:0",
    tolerance: float = 2e-3,
    benchmark_seq_len: int = 1024,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run deterministic forward + backward self-test & timing against live ``modeling_qwen4_moe``."""
    import torch
    import torch.nn.functional as F

    mod, info = discover_qwen4_gdn_module()
    if mod is None or not info.get("found_callable"):
        return {
            "device": device,
            "passed": False,
            "discovery": info,
            "reason": info.get("reason", "qwen4 GDN function not found"),
        }

    mod_name = mod.__name__
    orig_fn = _ORIGINAL_DELTA_RULES.get(mod_name)
    if orig_fn is None:
        orig_fn = getattr(mod, "torch_chunk_gated_delta_rule", None) or getattr(mod, "chunk_gated_delta_rule")

    gen = torch.Generator(device="cpu").manual_seed(20261209)

    # 1. Adversarial all-1s 64x64 unit lower-triangular inversion check
    adv_L = torch.tril(torch.ones((1, 2, 2, 64, 64), dtype=torch.float32)).to(device)
    adv_inv = invert_unit_lower_triangular_block(adv_L)
    eye = torch.eye(64, dtype=torch.float32, device=device)
    adv_err = float((adv_L @ adv_inv - eye).abs().max().item())

    # 2. Realistic BF16 forward + backward check (non-multiple-of-64 length S=195)
    B, S, Hv, D = 1, 195, 8, 64
    q0 = torch.randn((B, S, Hv, D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    k0 = torch.randn((B, S, Hv, D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    v0 = torch.randn((B, S, Hv, D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    g0 = (-F.softplus(torch.randn((B, S, Hv), generator=gen, dtype=torch.float32))).to(device=device)
    b0 = torch.sigmoid(torch.randn((B, S, Hv), generator=gen, dtype=torch.float32)).to(device=device, dtype=torch.bfloat16)
    grad_out = torch.randn((B, S, Hv, D), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)

    def _run(fn):
        q = q0.clone().detach().requires_grad_(True)
        k = k0.clone().detach().requires_grad_(True)
        v = v0.clone().detach().requires_grad_(True)
        g = g0.clone().detach().requires_grad_(True)
        b = b0.clone().detach().requires_grad_(True)
        out, state = fn(q, k, v, g, b, chunk_size=64, output_final_state=True, use_qk_l2norm_in_kernel=True)
        loss = (out.float() * grad_out.float()).sum()
        loss.backward()
        return out.detach(), state.detach(), (q.grad.detach(), k.grad.detach(), v.grad.detach(), g.grad.detach(), b.grad.detach())

    try:
        out_ref, state_ref, grads_ref = _run(orig_fn)
    except Exception as exc:
        return {
            "device": device,
            "passed": False,
            "discovery": info,
            "reason": f"upstream GDN reference call incompatible with expected signature: {type(exc).__name__}: {exc}",
        }

    out_npu, state_npu, grads_npu = _run(npu_chunk_gated_delta_rule)

    fwd_err = float((out_ref.float() - out_npu.float()).abs().max().item())
    state_err = float((state_ref.float() - state_npu.float()).abs().max().item())
    grad_names = ("dq", "dk", "dv", "dg", "dbeta")
    grad_errs = {
        name: float((gr.float() - gn.float()).abs().max().item())
        for name, gr, gn in zip(grad_names, grads_ref, grads_npu)
    }
    max_grad_err = max(grad_errs.values())

    # 3. Quick forward timing comparison at realistic sequence length
    timing: dict[str, Any] = {}
    try:
        Sb = int(benchmark_seq_len)
        qb = torch.randn((1, Sb, 16, 128), dtype=torch.bfloat16, device=device)
        kb = torch.randn((1, Sb, 16, 128), dtype=torch.bfloat16, device=device)
        vb = torch.randn((1, Sb, 16, 128), dtype=torch.bfloat16, device=device)
        gb = -F.softplus(torch.randn((1, Sb, 16), dtype=torch.float32, device=device))
        bb = torch.sigmoid(torch.randn((1, Sb, 16), dtype=torch.bfloat16, device=device))

        with torch.no_grad():
            # Warmup
            orig_fn(qb, kb, vb, gb, bb, chunk_size=64, use_qk_l2norm_in_kernel=True)
            npu_chunk_gated_delta_rule(qb, kb, vb, gb, bb, chunk_size=64, use_qk_l2norm_in_kernel=True)
            _sync_device(torch, device)

            t0 = time.perf_counter()
            for _ in range(3):
                orig_fn(qb, kb, vb, gb, bb, chunk_size=64, use_qk_l2norm_in_kernel=True)
            _sync_device(torch, device)
            orig_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

            t1 = time.perf_counter()
            for _ in range(3):
                npu_chunk_gated_delta_rule(qb, kb, vb, gb, bb, chunk_size=64, use_qk_l2norm_in_kernel=True)
            _sync_device(torch, device)
            npu_ms = (time.perf_counter() - t1) * 1000.0 / 3.0

        timing = {
            "seq_len": Sb,
            "orig_ms": round(orig_ms, 2),
            "npu_block_ms": round(npu_ms, 2),
            "speedup": round(orig_ms / max(npu_ms, 1e-6), 2),
        }
    except Exception as exc:
        timing = {"error": f"{type(exc).__name__}: {exc}"}

    passed = (
        adv_err <= 1e-4
        and fwd_err <= tolerance
        and state_err <= tolerance
        and max_grad_err <= tolerance
    )
    report = {
        "device": device,
        "discovery": info,
        "passed": passed,
        "tolerance": tolerance,
        "adversarial_all_ones_64_err": adv_err,
        "forward_max_abs_err": fwd_err,
        "final_state_max_abs_err": state_err,
        "grad_max_abs_errs": grad_errs,
        "timing": timing,
    }
    if verbose:
        speed_note = (
            f", orig={timing['orig_ms']}ms vs npu={timing['npu_block_ms']}ms ({timing['speedup']}x)"
            if "speedup" in timing
            else ""
        )
        print(
            f"[npu_gated_delta_rule_qwen4] self-test passed={passed} "
            f"(adv64={adv_err:.2e}, fwd={fwd_err:.2e}, state={state_err:.2e}, "
            f"max_grad={max_grad_err:.2e}{speed_note})",
            flush=True,
        )
    return report


def patch_qwen4_gated_delta_rule(
    *,
    device: str = "npu:0",
    mode: str = "auto",
    run_self_test: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Patch ``modeling_qwen4_moe.torch_chunk_gated_delta_rule`` safely according to ``mode``.

    Modes:
      - ``off``: do not patch.
      - ``auto``: verify math against live ``modeling_qwen4_moe``; patch if exact match passes
        (and if timing is available, only skip if upstream is already significantly faster).
      - ``force``: require exact mathematical match and always patch (raises on failure).
    """
    global _PATCH_REPORT
    if mode not in ("auto", "force", "off"):
        raise ValueError(f"Unsupported npu_fast_delta_rule mode: {mode!r}; choose auto|force|off")
    if mode == "off":
        return {"patched": False, "mode": "off", "reason": "disabled by --npu-fast-delta-rule off"}
    if _PATCH_REPORT is not None:
        return dict(_PATCH_REPORT)

    mod, info = discover_qwen4_gdn_module()
    if mod is None or not info.get("found_callable"):
        msg = f"Qwen4 GDN patch target unavailable: {info}"
        if mode == "force":
            raise RuntimeError(msg)
        if verbose:
            print(f"[npu_gated_delta_rule_qwen4][warn] {msg}; keeping upstream GDN", flush=True)
        _PATCH_REPORT = {"patched": False, "mode": mode, "discovery": info, "reason": msg}
        return dict(_PATCH_REPORT)

    mod_name = mod.__name__
    if mod_name not in _ORIGINAL_DELTA_RULES:
        _ORIGINAL_DELTA_RULES[mod_name] = (
            getattr(mod, "torch_chunk_gated_delta_rule", None)
            or getattr(mod, "chunk_gated_delta_rule")
        )

    test_report: dict[str, Any] | None = None
    if run_self_test:
        test_report = verify_npu_gated_delta_rule_qwen4(device=device, verbose=verbose)
        if not test_report.get("passed"):
            msg = f"NPU Gated DeltaNet self-test failed against {mod_name}: {test_report}"
            if mode == "force":
                raise RuntimeError(msg)
            if verbose:
                print(f"[npu_gated_delta_rule_qwen4][warn] {msg}; keeping upstream GDN", flush=True)
            _PATCH_REPORT = {
                "patched": False,
                "mode": mode,
                "module": mod_name,
                "self_test": test_report,
                "reason": "self_test_mismatch_kept_upstream",
            }
            return dict(_PATCH_REPORT)

        # In auto mode, if CANN 9.1 / torch_npu 2.10 native op is already faster (>1.25x faster
        # than our block-recursive kernel), keep native upstream automatically.
        timing = test_report.get("timing") or {}
        speedup = timing.get("speedup")
        if mode == "auto" and isinstance(speedup, (int, float)) and speedup < 0.8:
            if verbose:
                print(
                    f"[npu_gated_delta_rule_qwen4] upstream GDN already faster "
                    f"({timing.get('orig_ms')}ms vs {timing.get('npu_block_ms')}ms); keeping upstream",
                    flush=True,
                )
            _PATCH_REPORT = {
                "patched": False,
                "mode": mode,
                "module": mod_name,
                "self_test": test_report,
                "reason": "upstream_already_faster",
            }
            return dict(_PATCH_REPORT)

    patched_attrs: list[str] = []
    if hasattr(mod, "torch_chunk_gated_delta_rule"):
        mod.torch_chunk_gated_delta_rule = npu_chunk_gated_delta_rule
        patched_attrs.append("torch_chunk_gated_delta_rule")
    if hasattr(mod, "chunk_gated_delta_rule"):
        mod.chunk_gated_delta_rule = npu_chunk_gated_delta_rule
        patched_attrs.append("chunk_gated_delta_rule")

    _PATCH_REPORT = {
        "patched": bool(patched_attrs),
        "mode": mode,
        "module": mod_name,
        "patched_attrs": patched_attrs,
        "self_test": test_report,
    }
    if verbose:
        print(f"[npu_gated_delta_rule_qwen4] patched {mod_name}.{patched_attrs}", flush=True)
    return dict(_PATCH_REPORT)


def bind_model_gated_delta_rule(model: Any, *, verbose: bool = True) -> int:
    """Rebind per-instance ``chunk_gated_delta_rule`` attributes on loaded Qwen4 GDN layers."""
    count = 0
    for _, module in model.named_modules():
        if hasattr(module, "chunk_gated_delta_rule") and callable(getattr(module, "chunk_gated_delta_rule")):
            setattr(module, "chunk_gated_delta_rule", npu_chunk_gated_delta_rule)
            count += 1
    if verbose:
        print(f"[npu_gated_delta_rule_qwen4] bound {count} linear-attention layer instances", flush=True)
    return count
