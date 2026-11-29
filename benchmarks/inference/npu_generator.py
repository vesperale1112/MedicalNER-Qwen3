"""Ascend NPU & CUDA compatible two-stage Qwen3-8B + dual LoRA generator.

Key differences vs ``agent/semantic/runtime.py``:
- First-class Ascend NPU (``torch_npu``) + CUDA support (``--device auto|npu|cuda``).
- Runs ``docker/npu_flash_attn.py`` runtime SDPA self-test on NPU before loading the
  8B model so left-padded BF16 batch generation uses verified attention math.
- Disables the fragile byte-for-byte ``base_input_sha256`` check on the base model
  directory while still verifying adapter stage, completion, file digest, in-memory
  LoRA weight fingerprint, and finite parameter values.
- Includes read-only in-memory compatibility for older PEFT versions if ever run
  outside the updated Docker v2.0 image (never modifies adapter files on disk).
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
DOCKER_DIR = ROOT / "docker"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from generative.chat import render_prompt
from generative.train import adapter_fingerprint
from kg_agent.choice_backend import adapter_files_digest
from semantic import protocol as base_protocol
from semantic.data import sha
from semantic.runtime import decode_completion

_INERT_PEFT_FIELD_DEFAULTS = {
    "corda_config": (None,),
    "eva_config": (None,),
    "exclude_modules": (None,),
    "lora_bias": (False, None),
    "qalora_group_size": (16, None),
    "target_parameters": (None,),
    "trainable_token_indices": (None,),
    "use_qalora": (False, None),
    "use_rslora": (False, None),
    "use_dora": (False, None),
    "megatron_config": (None,),
    "megatron_core": ("megatron.core", None),
    "loftq_config": ({}, None),
    "alpha_pattern": ({}, None),
    "rank_pattern": ({}, None),
}


def check_adapter_manifest(
    path: str | Path,
    stage: str,
    *,
    require_protocol_sha256: str | None = None,
) -> dict:
    """Validate LoRA adapter manifest & files without requiring base_input_sha256."""
    if stage not in ("entities", "relations"):
        raise ValueError(f"Unknown semantic adapter stage: {stage!r}")
    adapter_dir = Path(path)
    manifest_path = adapter_dir / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing training_manifest.json in {adapter_dir}")
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    if receipt.get("contract") != base_protocol.CONTRACT or receipt.get("stage") != stage:
        raise ValueError(
            f"Adapter at {adapter_dir} has contract={receipt.get('contract')!r}, "
            f"stage={receipt.get('stage')!r}; expected {base_protocol.CONTRACT!r} / {stage!r}"
        )
    if (
        receipt.get("completed") is not True
        or receipt.get("smoke_only") is not False
        or receipt.get("failed") is True
    ):
        raise ValueError(f"Adapter at {adapter_dir} is not a completed non-smoke semantic adapter")
    if require_protocol_sha256 is not None and receipt.get("protocol_sha256") != require_protocol_sha256:
        raise ValueError("Semantic protocol differs from the training receipt")
    actual_files_sha = adapter_files_digest(adapter_dir)
    if receipt.get("adapter_files_sha256") != actual_files_sha:
        raise ValueError(f"Adapter files in {adapter_dir} differ from training_manifest.json")
    if not isinstance(receipt.get("adapter_final_sha256"), str) or len(receipt["adapter_final_sha256"]) != 64:
        raise ValueError(f"Adapter manifest in {adapter_dir} has no valid adapter_final_sha256")
    return receipt


def _detect_device(torch_module, requested: str = "auto") -> tuple[str, dict[str, Any]]:
    """Detect Ascend NPU or CUDA device and report runtime metadata."""
    requested = (requested or "auto").lower()
    if requested not in ("auto", "npu", "cuda"):
        raise ValueError(f"Unsupported --device {requested!r}; choose 'auto', 'npu', or 'cuda'")

    torch_npu_version = None
    if requested in ("auto", "npu"):
        try:
            import torch_npu  # type: ignore

            torch_npu_version = getattr(torch_npu, "__version__", "installed")
        except ImportError:
            if requested == "npu":
                raise RuntimeError("Requested --device npu, but torch_npu could not be imported")

    npu_avail = bool(hasattr(torch_module, "npu") and torch_module.npu.is_available())
    cuda_avail = bool(hasattr(torch_module, "cuda") and torch_module.cuda.is_available())

    if requested == "npu" or (requested == "auto" and npu_avail):
        if not npu_avail:
            raise RuntimeError(
                "Ascend NPU is not available (torch.npu.is_available() == False). "
                "Check ASCEND_VISIBLE_DEVICES / container NPU mapping."
            )
        bf16_check = getattr(torch_module.npu, "is_bf16_supported", None)
        if callable(bf16_check) and not bf16_check():
            raise RuntimeError("BF16 support on Ascend NPU is required for semantic inference")
        return "npu", {
            "device": "npu",
            "torch_version": getattr(torch_module, "__version__", "unknown"),
            "torch_npu_version": torch_npu_version,
            "device_count": int(torch_module.npu.device_count()),
        }

    if requested == "cuda" or (requested == "auto" and cuda_avail):
        if not cuda_avail or not torch_module.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA GPU is required when using CUDA")
        return "cuda", {
            "device": "cuda",
            "torch_version": getattr(torch_module, "__version__", "unknown"),
            "torch_npu_version": None,
            "device_count": int(torch_module.cuda.device_count()),
        }

    raise RuntimeError(
        "No supported BF16 accelerator found (neither Ascend NPU nor CUDA GPU is available)."
    )


def _clear_device_cache(torch_module, device_type: str) -> None:
    if device_type == "npu" and hasattr(torch_module, "npu"):
        torch_module.npu.empty_cache()
    elif device_type == "cuda" and hasattr(torch_module, "cuda"):
        torch_module.cuda.empty_cache()


def _is_oom_error(torch_module, exc: BaseException) -> bool:
    oom_types = []
    for candidate in (
        getattr(torch_module, "OutOfMemoryError", None),
        getattr(getattr(torch_module, "cuda", None), "OutOfMemoryError", None),
    ):
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            oom_types.append(candidate)
    if oom_types and isinstance(exc, tuple(oom_types)):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("out of memory", "aclrtmalloc", "hbm", "oom"))


def _build_compat_lora_config(adapter_path: str | Path, lora_config_cls):
    """Filter unknown inert fields from adapter_config.json only if PEFT is older."""
    cfg_path = Path(adapter_path) / "adapter_config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    sig = inspect.signature(lora_config_cls.__init__)
    accepted = set(sig.parameters) - {"self"}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return None
    unknown = [key for key in raw if key not in accepted]
    if not unknown:
        return None
    unsupported_active = []
    filtered = {}
    for key, value in raw.items():
        if key in accepted:
            filtered[key] = value
        else:
            allowed_defaults = _INERT_PEFT_FIELD_DEFAULTS.get(key)
            if allowed_defaults is None or value not in allowed_defaults:
                unsupported_active.append((key, value))
    if unsupported_active:
        raise RuntimeError(
            f"Installed PEFT does not support active LoRA fields in {cfg_path}: {unsupported_active}. "
            "Rebuild the NPU Docker image with peft==0.17.1."
        )
    return lora_config_cls(**filtered)


def _load_first_adapter(PeftModel, LoraConfig, base_model_obj, adapter_path, adapter_name: str):
    try:
        return PeftModel.from_pretrained(
            base_model_obj, adapter_path, adapter_name=adapter_name,
            is_trainable=False, local_files_only=True,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        compat_cfg = _build_compat_lora_config(adapter_path, LoraConfig)
        if compat_cfg is None:
            raise
        return PeftModel.from_pretrained(
            base_model_obj, adapter_path, adapter_name=adapter_name,
            is_trainable=False, local_files_only=True, config=compat_cfg,
        )


def _load_additional_adapter(peft_model, LoraConfig, adapter_path, adapter_name: str):
    try:
        peft_model.load_adapter(
            adapter_path, adapter_name=adapter_name,
            is_trainable=False, local_files_only=True,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        compat_cfg = _build_compat_lora_config(adapter_path, LoraConfig)
        if compat_cfg is None:
            raise
        peft_model.load_adapter(
            adapter_path, adapter_name=adapter_name,
            is_trainable=False, local_files_only=True, peft_config=compat_cfg,
        )


def _setup_npu_sdpa(device_type: str, requested_attn: str, torch_module) -> tuple[str, dict[str, Any] | None]:
    """Verify & patch Ascend NPU SDPA before model load when on NPU."""
    if requested_attn == "eager":
        return "eager", {"mode": "forced_eager", "recommended_attn_implementation": "eager"}
    if device_type != "npu":
        return "sdpa", None
    # Import standalone docker/npu_flash_attn.py (from site-packages or repo docker/)
    npu_fa_mod = None
    try:
        import npu_flash_attn as npu_fa_mod  # type: ignore
    except ImportError:
        if DOCKER_DIR.is_dir() and str(DOCKER_DIR) not in sys.path:
            sys.path.insert(0, str(DOCKER_DIR))
        try:
            import npu_flash_attn as npu_fa_mod  # type: ignore
        except ImportError:
            npu_fa_mod = None
    if npu_fa_mod is not None and hasattr(npu_fa_mod, "verify_and_patch_npu_sdpa"):
        report = npu_fa_mod.verify_and_patch_npu_sdpa(
            device="npu", dtype=torch_module.bfloat16, verbose=True
        )
        attn_impl = (
            report.get("recommended_attn_implementation", "sdpa")
            if requested_attn == "auto" else requested_attn
        )
        return attn_impl, report
    return ("sdpa" if requested_attn == "auto" else requested_attn), {
        "warning": "npu_flash_attn module not found; using unverified PyTorch SDPA",
    }


class SemanticModelGenerator:
    """Length-bucketed deterministic or sampled generator for Ascend NPU and CUDA."""

    def __init__(
        self,
        base_model: str | Path,
        entity_adapter: str | Path,
        relation_adapter: str | Path,
        *,
        max_input_tokens: int = 8192,
        max_new_tokens: int = 4096,
        batch_size: int = 4,
        device: str = "auto",
        attn_implementation: str = "auto",
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        require_protocol_sha256: str | None = None,
        verify_weight_fingerprint: bool = True,
        clock=time.monotonic,
    ):
        if any(type(v) is not int or v < 1 for v in (max_input_tokens, max_new_tokens, batch_size)):
            raise ValueError("Token budgets and batch size must be positive integers")
        if attn_implementation not in ("auto", "sdpa", "eager"):
            raise ValueError(f"Unsupported --attn-implementation: {attn_implementation!r}")
        if do_sample:
            temperature = 0.6 if temperature is None else float(temperature)
            top_p = 0.9 if top_p is None else float(top_p)
            if not (math.isfinite(temperature) and temperature > 0.0):
                raise ValueError("--temperature must be a finite positive float when --do-sample is set")
            if not (math.isfinite(top_p) and 0.0 < top_p <= 1.0):
                raise ValueError("--top-p must be in (0, 1] when --do-sample is set")
        else:
            temperature = None
            top_p = None
        base_path = Path(base_model)
        if not base_path.is_dir() or not (base_path / "config.json").is_file():
            raise FileNotFoundError(
                f"Base model directory not found or missing config.json: {base_path}"
            )

        self.receipts = {
            stage: check_adapter_manifest(
                path, stage, require_protocol_sha256=require_protocol_sha256
            )
            for stage, path in (("entities", entity_adapter), ("relations", relation_adapter))
        }

        import torch
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device_type, self.device_info = _detect_device(torch, device)
        self.device_info["base_model"] = str(base_path)
        self.device_info["base_input_sha256_check"] = "disabled"
        self.do_sample = bool(do_sample)
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.device_info["decoding"] = {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if self.seed is not None:
            self._apply_seed(self.seed)

        selected_attn, self.sdpa_verification = _setup_npu_sdpa(
            self.device_type, attn_implementation, torch
        )
        self.attn_implementation = selected_attn
        self.device_info["attn_implementation"] = selected_attn

        self.tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            str(base_path),
            torch_dtype=torch.bfloat16,
            attn_implementation=selected_attn,
            local_files_only=True,
        )
        self.model = _load_first_adapter(PeftModel, LoraConfig, model, str(entity_adapter), "entities")
        self.weight_verification: dict[str, dict[str, Any]] = {}

        def ensure_exact(stage: str, path: str | Path) -> None:
            expected = self.receipts[stage]["adapter_final_sha256"]
            if not verify_weight_fingerprint:
                self.weight_verification[stage] = {
                    "expected_sha256": expected,
                    "skipped": True,
                }
                return
            attempts = 1
            actual = adapter_fingerprint(self.model, stage)
            if actual != expected:
                _load_additional_adapter(self.model, LoraConfig, str(path), stage)
                attempts += 1
                actual = adapter_fingerprint(self.model, stage)
            if actual != expected:
                raise RuntimeError(
                    f"Loaded {stage} adapter differs from exact training fingerprint "
                    f"(expected {expected}, got {actual})"
                )
            self.weight_verification[stage] = {
                "expected_sha256": expected,
                "loaded_sha256": actual,
                "load_attempts": attempts,
            }

        ensure_exact("entities", entity_adapter)
        _load_additional_adapter(self.model, LoraConfig, str(relation_adapter), "relations")
        ensure_exact("relations", relation_adapter)
        if verify_weight_fingerprint and (
            adapter_fingerprint(self.model, "entities") != self.receipts["entities"]["adapter_final_sha256"]
        ):
            raise RuntimeError("Loading relation adapter unexpectedly altered the entity adapter")

        self.model = self.model.to(self.device_type).eval()

        if verify_weight_fingerprint:
            for stage in ("entities", "relations"):
                actual = adapter_fingerprint(self.model, stage)
                if actual != self.receipts[stage]["adapter_final_sha256"]:
                    raise RuntimeError(
                        f"Moving model to {self.device_type} altered the {stage} adapter"
                    )
                self.weight_verification[stage]["device_sha256"] = actual
                if self.device_type == "cuda":
                    self.weight_verification[stage]["cuda_sha256"] = actual
                elif self.device_type == "npu":
                    self.weight_verification[stage]["npu_sha256"] = actual

        for name, parameter in self.model.named_parameters():
            if "lora_" in name and not torch.isfinite(parameter).all().item():
                raise RuntimeError("Non-finite inference adapter parameter: " + name)

        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.clock = clock

    def _apply_seed(self, seed: int) -> None:
        seed_int = int(seed) & 0x7FFFFFFF
        manual_seed = getattr(self.torch, "manual_seed", None)
        if callable(manual_seed):
            manual_seed(seed_int)
        if self.device_type == "npu" and hasattr(self.torch, "npu"):
            npu_seed = getattr(self.torch.npu, "manual_seed_all", None) or getattr(self.torch.npu, "manual_seed", None)
            if callable(npu_seed):
                npu_seed(seed_int)
        elif self.device_type == "cuda" and hasattr(self.torch, "cuda"):
            cuda_seed = getattr(self.torch.cuda, "manual_seed_all", None) or getattr(self.torch.cuda, "manual_seed", None)
            if callable(cuda_seed):
                cuda_seed(seed_int)

    def _failure(self, prompt: str, stage: str, error: str, **extra) -> dict:
        return {
            "completion_text": "",
            "trace": {
                "output_contract": base_protocol.CONTRACT,
                "stage": stage,
                "prompt_sha256": sha(prompt),
                "complete": False,
                "eos_observed": False,
                "generated_tokens": 0,
                "generated_token_ids": [],
                "completion_text": "",
                "budget_exhausted": False,
                "deadline_exhausted": False,
                "error": error,
                **extra,
            },
        }

    def generate(self, prompt: str, stage: str, *, deadline=None) -> dict:
        return self.generate_many([prompt], stage, deadline=deadline)[0]

    def generate_many(self, prompts: list[str], stage: str, *, deadline=None) -> list[dict]:
        if stage not in ("entities", "relations"):
            raise ValueError(f"Unknown semantic inference stage: {stage!r}")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic timestamp")
        outputs: list[Any] = [None] * len(prompts)
        prepared = []
        context_max = getattr(self.model.config, "max_position_embeddings", None)
        for index, prompt in enumerate(prompts):
            rendered = render_prompt(self.tokenizer, prompt)
            length = len(self.tokenizer.encode(rendered, add_special_tokens=False))
            if length > self.max_input_tokens or (context_max and length + self.max_new_tokens > context_max):
                outputs[index] = self._failure(
                    prompt, stage, "input_budget_exceeded_no_truncation", prompt_tokens=length
                )
            else:
                prepared.append((length, index, rendered))
        prepared.sort(key=lambda row: (row[0], row[1]))
        self.model.set_adapter(stage)

        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        generator = self

        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return deadline is not None and generator.clock() >= deadline

        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            num_beams=1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p
        config = GenerationConfig(**gen_kwargs)

        def run_batch(batch, retries: int = 0):
            if deadline is not None and self.clock() >= deadline:
                for length, index, _ in batch:
                    outputs[index] = self._failure(
                        prompts[index], stage, "deadline_before_generation",
                        deadline_exhausted=True, prompt_tokens=length,
                    )
                return
            started = self.clock()
            retry_smaller = False
            try:
                if self.do_sample and self.seed is not None:
                    # Derive a deterministic batch seed from (run_seed, stage, prompt hashes)
                    # so resumed runs stay reproducible regardless of prior cached docs.
                    batch_key = f"{self.seed}:{stage}:" + ",".join(sha(prompts[row[1]])[:12] for row in batch)
                    self._apply_seed(int(sha(batch_key)[:8], 16))
                inputs = self.tokenizer(
                    [row[2] for row in batch],
                    add_special_tokens=False,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                ).to(self.model.device)
                width = inputs["input_ids"].shape[1]
                with self.torch.inference_mode():
                    generated = self.model.generate(
                        **inputs,
                        generation_config=config,
                        stopping_criteria=StoppingCriteriaList([Deadline()]),
                        use_model_defaults=False,
                    )
                suffixes = generated[:, width:].tolist()
                if len(suffixes) != len(batch):
                    raise RuntimeError("Generation returned the wrong batch size")
                expired = deadline is not None and self.clock() >= deadline
                for (length, index, rendered), suffix in zip(batch, suffixes):
                    result = decode_completion(
                        self.tokenizer, suffix,
                        max_new_tokens=self.max_new_tokens,
                        deadline_exhausted=expired,
                    )
                    result["trace"].update(
                        stage=stage,
                        prompt_tokens=length,
                        prompt_sha256=sha(prompts[index]),
                        rendered_prompt_sha256=sha(rendered),
                        elapsed_seconds=max(0.0, self.clock() - started),
                        batch_size=len(batch),
                        oom_retries=retries,
                        max_new_tokens=self.max_new_tokens,
                    )
                    outputs[index] = result
            except Exception as exc:
                if _is_oom_error(self.torch, exc) and len(batch) > 1:
                    retry_smaller = True
                else:
                    for length, index, _ in batch:
                        outputs[index] = self._failure(
                            prompts[index], stage, f"{type(exc).__name__}: {exc}",
                            prompt_tokens=length,
                            oom_retries=retries,
                            elapsed_seconds=max(0.0, self.clock() - started),
                        )
            if retry_smaller:
                inputs = generated = None
                _clear_device_cache(self.torch, self.device_type)
                middle = len(batch) // 2
                run_batch(batch[:middle], retries + 1)
                run_batch(batch[middle:], retries + 1)

        for start in range(0, len(prepared), self.batch_size):
            run_batch(prepared[start:start + self.batch_size])
        return outputs
