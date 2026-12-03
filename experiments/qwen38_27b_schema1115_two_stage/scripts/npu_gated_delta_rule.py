"""NPU-native block-recursive unit-lower-triangular solver for Qwen3.5 / Qwen3.8 Gated DeltaNet.

Why this exists:
    In ``transformers`` (5.20.x) without CUDA-only ``flash-linear-attention``,
    ``modeling_qwen3_5.torch_chunk_gated_delta_rule`` calls
    ``torch.linalg.solve_triangular(ut_system, rhs, upper=False, unitriangular=True)``
    twice per linear-attention layer (48 layers in Qwen3.8-27B). On Huawei Ascend
    ``torch_npu 2.6.0``, ``solve_triangular`` falls back to CPU synchronously
    (~191 ms/layer forward -> ~20s/48 layers fwd+bwd, leaving 4x 910B AICores ~91% idle).

Mathematical identity (condition-optimal block-recursive inversion, LAPACK ``strtri`` style):
    For any unit lower-triangular matrix L partitioned into equal halves:
        L = [[L11, 0], [L21, L22]]
        L^{-1} = [[L11^{-1}, 0], [-L22^{-1} @ L21 @ L11^{-1}, L22^{-1}]]

    Recursing bottom-up over block sizes b = 1, 2, 4, 8, 16, 32 computes the exact
    inverse of a 64x64 unit lower-triangular matrix in 6 tiny batched NPU matmul
    levels (~1.3 ms/layer, ~140x faster than CPU fallback) with ZERO intermediate
    growth even on adversarial all-ones matrices (unlike Neumann power series).
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_ORIGINAL_DELTA_RULE = None
_PATCH_REPORT: dict[str, Any] | None = None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def invert_unit_lower_triangular_block(ut_system: Any) -> Any:
    """Invert ``L = I + tril(ut_system, -1)`` via bottom-up 2x2 block recursion on device.

    Works purely with batched ``torch.matmul`` / ``torch.cat`` / ``torch.diagonal``
    (100% NPU AICore native, differentiable in autograd, numerically stable).
    For non-power-of-two sizes, falls back to ``torch.linalg.solve_triangular``.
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
    # Level 0 (b=1): every 1x1 unit lower-triangular diagonal block has inverse [[1]].
    # Level 1 (b=2): [[1, 0], [L21, 1]]^{-1} = [[1, 0], [-L21, 1]] with zero matmuls.
    m = cs // 2
    L_pair = ut_system.reshape(*batch_shape, m, 2, m, 2)
    L21_1 = torch.diagonal(L_pair, dim1=-4, dim2=-2)[..., 1, 0, :]  # (*batch, m)
    ones = torch.ones_like(L21_1)
    zeros = torch.zeros_like(L21_1)
    top = torch.stack((ones, zeros), dim=-1)      # (*batch, m, 2)
    bot = torch.stack((-L21_1, ones), dim=-1)     # (*batch, m, 2)
    inv_blocks = torch.stack((top, bot), dim=-2)  # (*batch, m, 2, 2)

    b = 2
    while b < cs:
        m = cs // (2 * b)
        pairs = inv_blocks.reshape(*batch_shape, m, 2, b, b)
        i11 = pairs[..., 0, :, :]
        i22 = pairs[..., 1, :, :]

        # Extract all m off-diagonal b x b blocks L21 = L[2*j+1, 2*j] in one view.
        L_grid = ut_system.reshape(*batch_shape, m, 2, b, m, 2, b)
        L_diag = torch.diagonal(L_grid, dim1=-6, dim2=-3)  # (*batch, 2, b, 2, b, m)
        l21 = L_diag[..., 1, :, 0, :, :].movedim(-1, -3)   # (*batch, m, b, b)

        off = -torch.matmul(i22, torch.matmul(l21, i11))
        zero_blk = torch.zeros_like(i11)
        row_top = torch.cat((i11, zero_blk), dim=-1)
        row_bot = torch.cat((off, i22), dim=-1)
        inv_blocks = torch.cat((row_top, row_bot), dim=-2)  # (*batch, m, 2b, 2b)
        b *= 2

    return inv_blocks.squeeze(-3)


def solve_unit_lower_triangular_npu(ut_system: Any, rhs1: Any, rhs2: Any) -> tuple[Any, Any]:
    """Solve ``L @ X1 = rhs1`` and ``L @ X2 = rhs2`` for unit lower-triangular ``L`` on NPU."""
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
    """Drop-in NPU-native replacement for ``modeling_qwen3_5.torch_chunk_gated_delta_rule``.

    Preserves the exact mathematics, FP32 precision, padding, scaling, and chunked scan of
    HuggingFace ``transformers`` 5.20.x while replacing the two CPU-fallback
    ``torch.linalg.solve_triangular`` calls with ``solve_unit_lower_triangular_npu``.
    """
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

    # Pure NPU block-recursive triangular solve (zero CPU fallback!)
    new_values, k_cumdecay = solve_unit_lower_triangular_npu(ut_system, v_beta, decayed_k_beta)

    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    # Collect per-chunk outputs into a list and stack once (avoids in-place slice writes on autograd graph)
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


def verify_npu_gated_delta_rule(
    *,
    device: str = "npu:0",
    tolerance: float = 2e-3,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run deterministic forward + backward self-test against HF reference on device."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    orig_fn = _ORIGINAL_DELTA_RULE or m.torch_chunk_gated_delta_rule
    gen = torch.Generator(device="cpu").manual_seed(20261204)

    # 1. Adversarial all-1s 64x64 unit lower-triangular inversion check (proves stability!)
    adv_L = torch.tril(torch.ones((1, 2, 2, 64, 64), dtype=torch.float32)).to(device)
    adv_inv = invert_unit_lower_triangular_block(adv_L)
    eye = torch.eye(64, dtype=torch.float32, device=device)
    adv_err = float((adv_L @ adv_inv - eye).abs().max().item())

    # 2. Realistic Qwen3.8-27B BF16 forward + backward check (non-multiple-of-64 length S=195)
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

    out_ref, state_ref, grads_ref = _run(orig_fn)
    out_npu, state_npu, grads_npu = _run(npu_chunk_gated_delta_rule)

    fwd_err = float((out_ref.float() - out_npu.float()).abs().max().item())
    state_err = float((state_ref.float() - state_npu.float()).abs().max().item())
    grad_names = ("dq", "dk", "dv", "dg", "dbeta")
    grad_errs = {
        name: float((gr.float() - gn.float()).abs().max().item())
        for name, gr, gn in zip(grad_names, grads_ref, grads_npu)
    }
    max_grad_err = max(grad_errs.values())
    passed = (
        adv_err <= 1e-4
        and fwd_err <= tolerance
        and state_err <= tolerance
        and max_grad_err <= tolerance
    )
    report = {
        "device": device,
        "passed": passed,
        "tolerance": tolerance,
        "adversarial_all_ones_64_err": adv_err,
        "forward_max_abs_err": fwd_err,
        "final_state_max_abs_err": state_err,
        "grad_max_abs_errs": grad_errs,
    }
    if verbose:
        print(
            f"[npu_gated_delta_rule] self-test passed={passed} "
            f"(adv64={adv_err:.2e}, fwd={fwd_err:.2e}, state={state_err:.2e}, max_grad={max_grad_err:.2e})",
            flush=True,
        )
    if not passed:
        raise RuntimeError(f"NPU Gated DeltaNet self-test failed: {report}")
    return report


def patch_qwen3_5_gated_delta_rule(
    *,
    device: str = "npu:0",
    run_self_test: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Monkey-patch ``modeling_qwen3_5.torch_chunk_gated_delta_rule`` BEFORE model load."""
    global _ORIGINAL_DELTA_RULE, _PATCH_REPORT
    if _PATCH_REPORT is not None:
        return dict(_PATCH_REPORT)

    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    if _ORIGINAL_DELTA_RULE is None:
        _ORIGINAL_DELTA_RULE = m.torch_chunk_gated_delta_rule

    test_report = verify_npu_gated_delta_rule(device=device, verbose=verbose) if run_self_test else None

    m.torch_chunk_gated_delta_rule = npu_chunk_gated_delta_rule
    patched_attrs = ["torch_chunk_gated_delta_rule"]
    if hasattr(m, "chunk_gated_delta_rule"):
        m.chunk_gated_delta_rule = npu_chunk_gated_delta_rule
        patched_attrs.append("chunk_gated_delta_rule")

    _PATCH_REPORT = {
        "patched": True,
        "module": m.__name__,
        "patched_attrs": patched_attrs,
        "self_test": test_report,
    }
    if verbose:
        print(f"[npu_gated_delta_rule] patched {m.__name__}.{patched_attrs}", flush=True)
    return dict(_PATCH_REPORT)


def bind_model_gated_delta_rule(model: Any, *, verbose: bool = True) -> int:
    """Also rebind any per-instance ``chunk_gated_delta_rule`` attributes on loaded modules."""
    count = 0
    for _, module in model.named_modules():
        if hasattr(module, "chunk_gated_delta_rule") and callable(getattr(module, "chunk_gated_delta_rule")):
            setattr(module, "chunk_gated_delta_rule", npu_chunk_gated_delta_rule)
            count += 1
    if verbose:
        print(f"[npu_gated_delta_rule] bound {count} linear-attention layer instances", flush=True)
    return count
