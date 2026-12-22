"""Model profile registry for unified KG40 inference across Qwen3-8B, Qwen3.5-9B, Qwen3.8-27B, and Qwen4-35B-A3B.

Centralizes default base model paths, trained two-stage LoRA adapter directories,
Ascend NPU Docker image tags, resource ratios (SJTU 1:20:120), prompt styles,
windowing geometry, and architecture-specific runtime flags so Python scripts,
shell wrappers, evaluators, and comparison tables stay 100% consistent.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = str(ROOT / "benchmarks" / "datasets" / "kg_40" / "dhy_pilot.json")
DEFAULT_PREDICTIONS_DIR = ROOT / "benchmarks" / "predictions"
DEFAULT_RESULT_DIR = ROOT / "benchmarks" / "result"

ADAPTER_MODES = ("lora", "base")
RUN_MODES = ("lora", "base", "both")


@dataclass(frozen=True)
class ModelProfile:
    """Declarative inference configuration for one model family."""

    name: str
    display_name: str
    base_model: str
    entity_adapter: str
    relation_adapter: str
    image_tag: str
    npu_count: int
    prompt_style: str
    short_chars: int
    window_overlap: int | None
    batch_size: int
    lora_output_stem: str
    base_output_stem: str
    default_mode: str = "both"
    trust_remote_code: bool = False
    ple_cpu_offload: bool = False
    npu_fast_delta_rule: bool = False
    experts_implementation: str = "auto"
    use_qwen4_encoding: bool = False

    def output_stem(self, adapter_mode: str) -> str:
        if adapter_mode == "lora":
            return self.lora_output_stem
        if adapter_mode == "base":
            return self.base_output_stem
        raise ValueError(f"Unsupported adapter_mode={adapter_mode!r}; expected one of {ADAPTER_MODES}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "base_model": self.base_model,
            "entity_adapter": self.entity_adapter,
            "relation_adapter": self.relation_adapter,
            "image_tag": self.image_tag,
            "npu_count": self.npu_count,
            "prompt_style": self.prompt_style,
            "short_chars": self.short_chars,
            "window_overlap": self.window_overlap,
            "batch_size": self.batch_size,
            "lora_output_stem": self.lora_output_stem,
            "base_output_stem": self.base_output_stem,
            "default_mode": self.default_mode,
            "trust_remote_code": self.trust_remote_code,
            "ple_cpu_offload": self.ple_cpu_offload,
            "npu_fast_delta_rule": self.npu_fast_delta_rule,
            "experts_implementation": self.experts_implementation,
            "use_qwen4_encoding": self.use_qwen4_encoding,
        }


MODEL_PROFILES: dict[str, ModelProfile] = {
    "qwen3-8b": ModelProfile(
        name="qwen3-8b",
        display_name="Qwen3-8B",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B",
        entity_adapter=str(
            ROOT / "models" / "medicalner-lora" / "adapters" / "entity_short_complete_lr1e4_r16_e2"
        ),
        relation_adapter=str(
            ROOT / "models" / "medicalner-lora" / "adapters" / "relation_short_canonical_complete_lr1e4_r16_e2"
        ),
        image_tag="v2.0",
        npu_count=1,
        prompt_style="legacy",
        short_chars=2400,
        window_overlap=None,
        batch_size=4,
        lora_output_stem="kg40_medicalner_lora",
        base_output_stem="kg40_qwen3_8b_base",
        default_mode="lora",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=False,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen3-8b-v2-ep1": ModelProfile(
        name="qwen3-8b-v2-ep1",
        display_name="Qwen3-8B (Schema 1115 v2 ep1)",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B",
        entity_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen3_8b_schema1115_v2_fixed_ep1" / "entities"
        ),
        relation_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen3_8b_schema1115_v2_fixed_ep1" / "relations"
        ),
        image_tag="v3.0",
        npu_count=1,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=4,
        lora_output_stem="kg40_qwen3_8b_schema1115_v2_fixed_ep1",
        base_output_stem="kg40_qwen3_8b_base",
        default_mode="lora",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=False,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen3-8b-v2-ep2": ModelProfile(
        name="qwen3-8b-v2-ep2",
        display_name="Qwen3-8B (Schema 1115 v2 ep2)",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B",
        entity_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen3_8b_schema1115_v2_fixed_ep2" / "entities"
        ),
        relation_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen3_8b_schema1115_v2_fixed_ep2" / "relations"
        ),
        image_tag="v3.0",
        npu_count=1,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=4,
        lora_output_stem="kg40_qwen3_8b_schema1115_v2_fixed_ep2",
        base_output_stem="kg40_qwen3_8b_base",
        default_mode="lora",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=False,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen35-9b-ep1": ModelProfile(
        name="qwen35-9b-ep1",
        display_name="Qwen3.5-9B (Schema 1115 v2 ep1)",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.5-9B",
        entity_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen35_9b_schema1115_v2_ep1" / "entities"
        ),
        relation_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen35_9b_schema1115_v2_ep1" / "relations"
        ),
        image_tag="v3.0",
        npu_count=1,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=2,
        lora_output_stem="kg40_qwen35_9b_schema1115_v2_ep1",
        base_output_stem="kg40_qwen35_9b_base",
        default_mode="lora",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=True,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen35-9b-ep2": ModelProfile(
        name="qwen35-9b-ep2",
        display_name="Qwen3.5-9B (Schema 1115 v2 ep2)",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.5-9B",
        entity_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen35_9b_schema1115_v2_ep2" / "entities"
        ),
        relation_adapter=str(
            ROOT / "outputs" / "imported_adapters" / "qwen35_9b_schema1115_v2_ep2" / "relations"
        ),
        image_tag="v3.0",
        npu_count=1,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=2,
        lora_output_stem="kg40_qwen35_9b_schema1115_v2_ep2",
        base_output_stem="kg40_qwen35_9b_base",
        default_mode="lora",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=True,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen38-27b": ModelProfile(
        name="qwen38-27b",
        display_name="Qwen3.8-27B",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B",
        entity_adapter=str(ROOT / "outputs" / "qwen38_27b_schema1115_two_stage" / "entities"),
        relation_adapter=str(ROOT / "outputs" / "qwen38_27b_schema1115_two_stage" / "relations"),
        image_tag="v3.0",
        npu_count=2,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=2,
        lora_output_stem="kg40_qwen38_27b_two_stage_lora",
        base_output_stem="kg40_qwen38_27b_base",
        default_mode="both",
        trust_remote_code=False,
        ple_cpu_offload=False,
        npu_fast_delta_rule=True,
        experts_implementation="auto",
        use_qwen4_encoding=False,
    ),
    "qwen4-35b": ModelProfile(
        name="qwen4-35b",
        display_name="Qwen4-35B-A3B",
        base_model="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B",
        entity_adapter=str(ROOT / "outputs" / "qwen4_35b_schema1115_two_stage" / "entities"),
        relation_adapter=str(ROOT / "outputs" / "qwen4_35b_schema1115_two_stage" / "relations"),
        image_tag="v4.0",
        npu_count=2,
        prompt_style="schema1115",
        short_chars=3200,
        window_overlap=600,
        batch_size=2,
        lora_output_stem="kg40_qwen4_35b_two_stage_lora",
        base_output_stem="kg40_qwen4_35b_base",
        default_mode="both",
        trust_remote_code=True,
        ple_cpu_offload=True,
        npu_fast_delta_rule=False,
        experts_implementation="grouped_mm",
        use_qwen4_encoding=True,
    ),
}

PROFILE_ALIASES: dict[str, str] = {
    "qwen3": "qwen3-8b",
    "qwen3_8b": "qwen3-8b",
    "qwen3-8b": "qwen3-8b",
    "medicalner": "qwen3-8b",
    "qwen3-8b-v2-ep1": "qwen3-8b-v2-ep1",
    "qwen3_8b_v2_ep1": "qwen3-8b-v2-ep1",
    "qwen3-8b-1115-v2-ep1": "qwen3-8b-v2-ep1",
    "qwen3-8b-v2-fixed-ep1": "qwen3-8b-v2-ep1",
    "qwen3-8b-v2": "qwen3-8b-v2-ep2",
    "qwen3-8b-v2-ep2": "qwen3-8b-v2-ep2",
    "qwen3_8b_v2_ep2": "qwen3-8b-v2-ep2",
    "qwen3-8b-1115-v2": "qwen3-8b-v2-ep2",
    "qwen3-8b-1115-v2-ep2": "qwen3-8b-v2-ep2",
    "qwen3-8b-v2-fixed-ep2": "qwen3-8b-v2-ep2",
    "qwen35-9b-ep1": "qwen35-9b-ep1",
    "qwen35_9b_ep1": "qwen35-9b-ep1",
    "qwen3.5-9b-ep1": "qwen35-9b-ep1",
    "qwen35-ep1": "qwen35-9b-ep1",
    "qwen35": "qwen35-9b-ep2",
    "qwen3.5": "qwen35-9b-ep2",
    "qwen35-9b": "qwen35-9b-ep2",
    "qwen3.5-9b": "qwen35-9b-ep2",
    "qwen35-9b-ep2": "qwen35-9b-ep2",
    "qwen35_9b_ep2": "qwen35-9b-ep2",
    "qwen3.5-9b-ep2": "qwen35-9b-ep2",
    "qwen35-ep2": "qwen35-9b-ep2",
    "qwen38": "qwen38-27b",
    "qwen3.8": "qwen38-27b",
    "qwen3.8-27b": "qwen38-27b",
    "qwen38_27b": "qwen38-27b",
    "qwen38-27b": "qwen38-27b",
    "qwen4": "qwen4-35b",
    "qwen4_35b": "qwen4-35b",
    "qwen4-35b": "qwen4-35b",
    "qwen4-35b-a3b": "qwen4-35b",
    "qwen4_35b_a3b": "qwen4-35b",
}


def resolve_profile_name(name: str | None) -> str:
    """Resolve user-supplied profile name or alias to a canonical profile key."""
    if not name:
        return "qwen3-8b"
    key = name.strip().lower()
    if key in PROFILE_ALIASES:
        return PROFILE_ALIASES[key]
    raise ValueError(
        f"Unsupported --profile {name!r}; expected one of {tuple(MODEL_PROFILES.keys())}"
    )


def get_profile(name: str | None) -> ModelProfile:
    return MODEL_PROFILES[resolve_profile_name(name)]


def infer_profile_from_model_type(model_type: str | None) -> str | None:
    """Map HuggingFace config.json ``model_type`` to a canonical profile name."""
    if not model_type:
        return None
    mt = str(model_type).strip().lower()
    if "qwen4" in mt:
        return "qwen4-35b"
    if "qwen3_5" in mt or "qwen3.5" in mt or "qwen3_8" in mt or "qwen38" in mt:
        return "qwen38-27b"
    if mt == "qwen3":
        return "qwen3-8b"
    return None
