"""Non-training environment & model-load verification for Qwen3.5-9B on RTX 4090."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

V2_Q35 = Path(__file__).resolve().parents[1]
EXP1115 = V2_Q35.parent
WORKSPACE = EXP1115.parents[2]
AGENT = V2_Q35 / "implementation/agent"
if not AGENT.exists():
    AGENT = V2_Q35.parents[2] / "agent"
MODEL = WORKSPACE / "models/Qwen3.5-9B"
DATA_DIR = EXP1115 / "v2_fixed/data"

os.environ.setdefault("TRITON_CACHE_DIR", str(WORKSPACE / ".cache/triton"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(AGENT))


def main() -> None:
    import fla
    import liger_kernel
    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_5
    import peft
    from peft import LoraConfig, get_peft_model
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from generative.chat import render_prompt
    from kg_agent.choice_backend import base_input_digest
    from semantic.data import encode_row

    print("=== 1. PACKAGE & CUDA CHECK ===", flush=True)
    print(f"python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.cuda.is_available()} devices={torch.cuda.device_count()}")
    print(f"transformers={transformers.__version__} peft={peft.__version__} fla={getattr(fla, '__version__', 'ok')} fla_device={fla.utils.device}")
    print(f"base_input_digest={base_input_digest(MODEL)}")

    print("\n=== 2. TOKENIZER, TEMPLATE & SMOKE DATA ENCODING ===", flush=True)
    cfg = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rendered = render_prompt(tok, "Test prompt")
    assert rendered.rstrip().endswith("</think>"), f"Unexpected template: {rendered!r}"
    for stage in ("entities", "relations"):
        rows = [json.loads(l) for l in (DATA_DIR / f"smoke_{stage}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        lens = [len(encode_row(r, tok, 5600)["input_ids"]) for r in rows]
        print(f"  smoke_{stage}: n={len(rows)} token_lens={lens} (all <=5600, eos_id={tok.eos_token_id})")

    print("\n=== 3. BF16 LOAD + LIGER + LORA DRY-RUN (NO TRAINING) ===", flush=True)
    apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=True, cross_entropy=False)
    t0 = time.time()
    model, load_info = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
        output_loading_info=True,
    )
    print(f"Loaded {type(model).__name__} in {time.time()-t0:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"  missing_keys={len(load_info['missing_keys'])} unexpected_keys={len(load_info['unexpected_keys'])} mismatched={len(load_info['mismatched_keys'])}")
    if load_info["missing_keys"]:
        raise RuntimeError(f"Unexpected missing keys: {load_info['missing_keys'][:10]}")

    lora_targets = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=lora_targets, task_type="CAUSAL_LM", bias="none",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    matched_suffixes = sorted({n.split(".")[-4] for n, _ in model.named_parameters() if "lora_A" in n})
    print(f"  LoRA trainable={trainable:,} / {total:,} ({trainable/total:.2%}) | adapted projections={matched_suffixes}")
    print(f"  GPU alloc after LoRA={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Single tiny forward-only check (no backward/optimizer update) to confirm FLA + Liger execute cleanly!
    sample = tok(rendered + "Disease\tDepression\tDepression", return_tensors="pt", add_special_tokens=False).to("cuda")
    model.eval()
    with torch.inference_mode():
        out = model(**sample)
    print(f"  Forward logits shape={tuple(out.logits.shape)} dtype={out.logits.dtype} finite={torch.isfinite(out.logits).all().item()}")
    print("\nALL QWEN3.5-9B ENVIRONMENT CHECKS PASSED (ready to train when requested)!")


if __name__ == "__main__":
    main()
