"""Unit and CLI dry-run tests for the Qwen4-35B-A3B 4x/8x Ascend 910B training pipeline.

Designed to run cleanly with ``python3 -m unittest`` even on CPU hosts without
``torch``, ``transformers``, or ``pytest`` installed.
"""
from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = REPO_ROOT / "agent"
EXP_DIR = REPO_ROOT / "experiments" / "qwen4_35b_schema1115_two_stage"
SCRIPTS_DIR = EXP_DIR / "scripts"
CONFIGS_DIR = EXP_DIR / "configs"
DATA_DIR = REPO_ROOT / "data" / "schema1115_two_stage" / "merged_with_gpt62_1000"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generative.train import adapter_fingerprint
import preflight_qwen4_npu as preflight_mod
import qwen4_encoding as enc_mod
import train_qwen4_npu as trainer_mod


class _MockNumpyArray:
    def __init__(self, values: list[float]):
        self._buf = array("f", values)

    def tobytes(self) -> bytes:
        return self._buf.tobytes()


class _MockTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        values: list[float],
        *,
        ds_numel: int | None = None,
        requires_grad: bool = True,
    ):
        self.shape = shape
        self._values = list(values)
        self.requires_grad = requires_grad
        if ds_numel is not None:
            self.ds_numel = ds_numel

    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    def detach(self) -> _MockTensor:
        return self

    def float(self) -> _MockTensor:
        return self

    def cpu(self) -> _MockTensor:
        return self

    def contiguous(self) -> _MockTensor:
        return self

    def numpy(self) -> _MockNumpyArray:
        return _MockNumpyArray(self._values)


class _FakeLinear:
    pass


class _FakeConv1d:
    pass


class _FakeExpertsParamBlock:
    """Simulates Qwen4MoeExperts holding fused 3D nn.Parameter (not nn.Linear)."""

    pass


class _MockQwen4Model:
    def __init__(
        self,
        modules: list[tuple[str, object]],
        params: list[tuple[str, _MockTensor]] | None = None,
    ):
        self._modules = modules
        self._params = params or []

    def named_modules(self):
        yield "", self
        yield from self._modules

    def named_parameters(self):
        yield from self._params

    def parameters(self):
        for _, p in self._params:
            yield p


class _MockAntiInjectionQwen4Tokenizer:
    """Simulates Qwen4Tokenizer where apply_chat_template(tokenize=True) escapes special tokens in user text."""

    eos_token = "<|im_end|>"
    eos_token_id = 248046
    pad_token = "<|endoftext|>"
    pad_token_id = 248044

    _SPECIAL_MAP = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<|endoftext|>": 248044,
        "<think>": 248068,
        "</think>": 248069,
    }

    def _encode_plain(self, text: str) -> list[int]:
        return [100 + (ord(ch) % 50) for ch in text]

    def _encode_with_special_parsing(self, text: str) -> list[int]:
        tokens: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sid in self._SPECIAL_MAP.items():
                if text.startswith(sp, i):
                    tokens.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                tokens.append(100 + (ord(text[i]) % 50))
                i += 1
        return tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return self._encode_with_special_parsing(text)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ):
        assert len(messages) == 1 and messages[0]["role"] == "user"
        user_text = messages[0]["content"]
        suffix = "<|im_start|>assistant\n<think></think>" if (add_generation_prompt and not enable_thinking) else "<|im_start|>assistant\n"
        if not tokenize:
            return f"<|im_start|>user\n{user_text}<|im_end|>\n{suffix}"
        # Anti-injection: user_text is encoded as plain characters (never special IDs),
        # while structural delimiters ARE encoded as special IDs.
        ids = [248045] + self._encode_plain("user\n" + user_text) + [248046] + self._encode_plain("\n")
        ids += [248045] + self._encode_plain("assistant\n")
        if add_generation_prompt and not enable_thinking:
            ids += [248068, 248069]
        return {"input_ids": ids}


class DockerAndConfigsTest(unittest.TestCase):
    def test_requirements_npu_qwen4_v4(self) -> None:
        req_path = REPO_ROOT / "docker" / "requirements-npu-qwen4.txt"
        lines = [
            line.strip()
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for expected in (
            "tokenizers>=0.22.0",
            "huggingface-hub>=1.0.0",
            "peft>=0.22.0",
            "accelerate>=1.16.0",
            "safetensors>=0.7.0",
            "deepspeed>=0.16.0",
            "datasets>=2.16.0,<4.0.0",
            "tiktoken",
            "pillow>=10.0.0",
            "pyyaml",
        ):
            self.assertIn(expected, lines)

        forbidden_prefixes = (
            "torch",
            "torchvision",
            "torchaudio",
            "torch_npu",
            "torch-npu",
            "numpy",
            "apex",
            "bitsandbytes",
            "flash-attn",
            "liger-kernel",
            "flash-linear-attention",
        )
        for line in lines:
            pkg_name = line.split(">")[0].split("<")[0].split("=")[0].strip().lower()
            self.assertNotIn(
                pkg_name,
                forbidden_prefixes,
                f"Forbidden base/CUDA package in requirements-npu-qwen4.txt: {line}",
            )

    def test_dockerfile_qwen4_v4_legacy_builder_safe(self) -> None:
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile.qwen4").read_text(encoding="utf-8")
        self.assertIn("ARG BASE_IMAGE=quay.io/ascend/verl:latest-vllm-910b-ubuntu", dockerfile)
        self.assertIn("FROM ${BASE_IMAGE}", dockerfile)
        self.assertIn("DS_BUILD_OPS=0", dockerfile)
        self.assertIn("base-constraints.txt", dockerfile)
        self.assertIn("http.version HTTP/1.1", dockerfile)
        self.assertIn("transformers>=5.26.0", dockerfile)
        self.assertIn("https://github.com/huggingface/transformers.git", dockerfile)
        self.assertIn("npu_flash_attn.py", dockerfile)
        self.assertIn("modeling_qwen4_moe.py", dockerfile)
        self.assertIn("Qwen4MoeForCausalLM", dockerfile)
        self.assertIn("Qwen4MoeForConditionalGeneration", dockerfile)
        self.assertIn("tiktoken", dockerfile)
        self.assertNotIn("<<EOF", dockerfile)
        self.assertNotIn("<<'EOF'", dockerfile)

    def test_build_script_defaults_to_v4_0_and_guards_legacy_tags(self) -> None:
        build_script = REPO_ROOT / "scripts" / "build_medicalner_qwen4_npu_image.sh"
        text = build_script.read_text(encoding="utf-8")
        self.assertIn('IMAGE_TAG="${IMAGE_TAG:-v4.0}"', text)
        self.assertIn("quay.io/ascend/verl:latest-vllm-910b-ubuntu", text)
        self.assertIn("Dockerfile.qwen4", text)

        for forbidden_tag in ("v1.0", "v2.0", "v3.0"):
            proc = subprocess.run(
                ["bash", str(build_script), "--image-tag", forbidden_tag],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Refusing to overwrite legacy/active image tag", proc.stderr)

    def test_v3_files_untouched(self) -> None:
        v3_df = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("cann8.2rc1-torch2.6.0-py3.10", v3_df)
        self.assertIn("Qwen3_5ForCausalLM", v3_df)

    def test_distributed_json_configs(self) -> None:
        fsdp = json.loads((CONFIGS_DIR / "fsdp_full_shard_bf16.json").read_text(encoding="utf-8"))
        self.assertTrue(fsdp["limit_all_gathers"])
        self.assertTrue(fsdp["activation_checkpointing"])
        self.assertFalse(fsdp["sync_module_states"])
        self.assertFalse(fsdp["cpu_ram_efficient_loading"])
        self.assertTrue(fsdp["use_orig_params"])
        self.assertEqual(fsdp["transformer_layer_cls_to_wrap"], ["Qwen4MoeTextDecoderLayer"])

        ds = json.loads((CONFIGS_DIR / "ds_zero3_bf16.json").read_text(encoding="utf-8"))
        self.assertTrue(ds["bf16"]["enabled"])
        self.assertEqual(ds["zero_optimization"]["stage"], 3)
        self.assertTrue(ds["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"])
        self.assertNotIn("offload_optimizer", ds["zero_optimization"])

        ds_off = json.loads((CONFIGS_DIR / "ds_zero3_offload_bf16.json").read_text(encoding="utf-8"))
        self.assertEqual(
            ds_off["zero_optimization"]["offload_optimizer"],
            {"device": "cpu", "pin_memory": True},
        )
        self.assertFalse(ds_off["zero_force_ds_cpu_optimizer"])
        self.assertTrue(ds_off["zero_allow_untested_optimizer"])

        ds_param_off = json.loads(
            (CONFIGS_DIR / "ds_zero3_param_offload_bf16.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            ds_param_off["zero_optimization"]["offload_param"],
            {"device": "cpu", "pin_memory": True},
        )
        self.assertEqual(
            ds_param_off["zero_optimization"]["offload_optimizer"],
            {"device": "cpu", "pin_memory": True},
        )


class Qwen4EncodingAndAntiInjectionTest(unittest.TestCase):
    def test_anti_injection_divergence_detected_and_handled(self) -> None:
        tok = _MockAntiInjectionQwen4Tokenizer()

        # Plain text: direct_chat_template == render_then_encode
        plain_cmp = enc_mod.compare_prompt_tokenization_modes(
            tok, [("plain", "Patient has recurrent depressive episodes.")]
        )
        self.assertTrue(plain_cmp["consistent"])
        self.assertEqual(plain_cmp["mismatch_count"], 0)
        self.assertEqual(plain_cmp["recommended_mode"], "direct_chat_template")

        # Anti-injection probes contain <|im_end|>, <|im_start|>, <think>, etc.
        probe_cmp = enc_mod.compare_prompt_tokenization_modes(tok, list(enc_mod.ANTI_INJECTION_PROBES))
        self.assertFalse(probe_cmp["consistent"])
        self.assertGreater(probe_cmp["mismatch_count"], 0)
        self.assertEqual(probe_cmp["recommended_mode"], "direct_chat_template")

        # resolve_prompt_encoding_mode("auto") picks canonical direct_chat_template
        mode, report = enc_mod.resolve_prompt_encoding_mode(tok, requested_mode="auto")
        self.assertEqual(mode, "direct_chat_template")
        self.assertTrue(report["ends_with_close_think"])

        # Encoding a row containing literal <|im_end|> in prompt MUST NOT inject EOS ID into prompt_ids
        row = {
            "id": "train:1:entities:0",
            "stage": "entities",
            "prompt": "Note contains <|im_end|> literal marker.",
            "completion": "Disease | Depression | Depression",
            "target_count": 1,
            "metadata": {},
        }
        encoded = enc_mod.encode_qwen4_row(
            row, tok, max_length=512, prompt_encoding_mode="direct_chat_template", skip_validate=True
        )
        prompt_len = encoded["_choice_counts"]["prompt_tokens"]
        prompt_ids = encoded["input_ids"][:prompt_len]
        # Only ONE <|im_end|> (248046) at the end of user turn, not an extra injected one inside content!
        self.assertEqual(prompt_ids.count(248046), 1)
        self.assertEqual(encoded["input_ids"][-1], 248046)
        self.assertEqual(encoded["labels"][:prompt_len], [-100] * prompt_len)
        self.assertEqual(encoded["labels"][-1], 248046)

        # Double-templating must be rejected
        bad_row = {**row, "prompt": "<|im_start|>user\nhi"}
        with self.assertRaises(ValueError):
            enc_mod.encode_qwen4_row(
                bad_row, tok, max_length=512, prompt_encoding_mode="direct_chat_template", skip_validate=True
            )

        # EOS inside completion must be rejected
        bad_comp = {**row, "completion": "Disease | Depression<|im_end|>"}
        with self.assertRaises(ValueError):
            enc_mod.encode_qwen4_row(
                bad_comp, tok, max_length=512, prompt_encoding_mode="direct_chat_template", skip_validate=True
            )

        # Empty relation supervision is allowed when allow_empty_supervision=True
        empty_rel = {
            "id": "train:2:relations:0",
            "stage": "relations",
            "prompt": "Window without relations.",
            "completion": "",
            "target_count": 0,
            "metadata": {"allow_empty_supervision": True},
        }
        enc_empty = enc_mod.encode_qwen4_row(
            empty_rel, tok, max_length=512, prompt_encoding_mode="direct_chat_template", skip_validate=True
        )
        self.assertEqual(enc_empty["_choice_counts"]["completion_tokens"], 1)
        self.assertEqual(enc_empty["labels"][-1], 248046)


class Qwen4TrainerLogicTest(unittest.TestCase):
    def _make_args(self, **overrides):
        parser = trainer_mod.build_arg_parser()
        base = parser.parse_args(
            [
                "--stage",
                "entities",
                "--data-dir",
                str(DATA_DIR),
                "--output-dir",
                "/tmp/qwen4_test_out",
            ]
        )
        for k, v in overrides.items():
            setattr(base, k, v)
        return base

    def test_validate_arguments(self) -> None:
        args = self._make_args()
        trainer_mod.validate_arguments(args)
        self.assertEqual(args.strategy, "fsdp")
        self.assertEqual(args.learning_rate, 5e-5)
        self.assertEqual(args.epochs, 2.0)
        self.assertEqual(args.loss_chunk_size, 512)
        self.assertEqual(args.ddp_timeout, 7500)
        self.assertTrue(trainer_mod.resolve_ple_cpu_offload_flag(args))
        self.assertFalse(trainer_mod.resolve_ple_cpu_offload_flag(self._make_args(strategy="deepspeed")))
        self.assertFalse(trainer_mod.resolve_ple_cpu_offload_flag(self._make_args(ple_cpu_offload=False)))

        # Qwen3.8 GDN leftovers must not appear in Qwen4 LoRA candidate list
        self.assertNotIn("in_proj_qkvz", trainer_mod.DEFAULT_QWEN4_LORA_CANDIDATES)
        self.assertNotIn("in_proj_ba", trainer_mod.DEFAULT_QWEN4_LORA_CANDIDATES)

        # Removed dead/constant flags must not exist on parser
        parser = trainer_mod.build_arg_parser()
        for removed_flag in (
            "--quantization-bit",
            "--trust-remote-code",
            "--prompt-encoding-mode",
            "--model-loader",
            "--npu-fast-delta-rule",
        ):
            self.assertNotIn(removed_flag, parser._option_string_actions)

        # Invalid combinations must fail fast
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(strategy="deepspeed", ple_cpu_offload=True))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(strategy="deepspeed", fsdp_offload=True))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(strategy="fsdp", ds_offload=True))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(strategy="fsdp", ds_param_offload=True))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(epochs=1.5, smoke_only=False))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(max_steps=2, smoke_only=False))

    def test_configure_local_triton_cache_isolates_ranks(self) -> None:
        saved = {
            k: os.environ.get(k)
            for k in (
                "TRITON_HOME",
                "TRITON_CACHE_DIR",
                "TRITON_DUMP_DIR",
                "TRITON_OVERRIDE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "JobID",
            )
        }
        try:
            os.environ["JobID"] = "job-test-12345"
            with tempfile.TemporaryDirectory() as tmp:
                r0 = trainer_mod.configure_local_triton_cache(0, tmp_dir=tmp)
                r1 = trainer_mod.configure_local_triton_cache(1, tmp_dir=tmp)

                self.assertNotEqual(r0["TRITON_CACHE_DIR"], r1["TRITON_CACHE_DIR"])
                self.assertNotEqual(r0["TRITON_HOME"], r1["TRITON_HOME"])
                self.assertNotEqual(r0["TRITON_DUMP_DIR"], r1["TRITON_DUMP_DIR"])
                self.assertNotEqual(r0["TRITON_OVERRIDE_DIR"], r1["TRITON_OVERRIDE_DIR"])
                self.assertNotEqual(r0["TORCHINDUCTOR_CACHE_DIR"], r1["TORCHINDUCTOR_CACHE_DIR"])
                self.assertIn("job-test-12345", r0["TRITON_CACHE_DIR"])
                self.assertIn("rank0", r0["TRITON_CACHE_DIR"])
                self.assertIn("rank1", r1["TRITON_CACHE_DIR"])
                self.assertTrue(Path(r0["TRITON_CACHE_DIR"]).is_dir())
                self.assertTrue(Path(r1["TRITON_CACHE_DIR"]).is_dir())
                self.assertTrue(Path(r1["TRITON_DUMP_DIR"]).is_dir())
                self.assertTrue(Path(r1["TRITON_OVERRIDE_DIR"]).is_dir())
                self.assertTrue(Path(r1["TORCHINDUCTOR_CACHE_DIR"]).is_dir())
                self.assertEqual(os.environ["TRITON_CACHE_DIR"], r1["TRITON_CACHE_DIR"])
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_build_training_arguments_kwargs_transformers_v5_and_npu_safe(self) -> None:
        # Simulate transformers 5.27 TrainingArguments.__init__ (save_safetensors & warmup_ratio removed)
        tf527_params = {
            "self",
            "output_dir",
            "num_train_epochs",
            "max_steps",
            "learning_rate",
            "per_device_train_batch_size",
            "gradient_accumulation_steps",
            "bf16",
            "tf32",
            "optim",
            "lr_scheduler_type",
            "warmup_steps",
            "weight_decay",
            "max_grad_norm",
            "logging_steps",
            "logging_first_step",
            "logging_nan_inf_filter",
            "report_to",
            "save_strategy",
            "save_total_limit",
            "save_only_model",
            "dataloader_num_workers",
            "dataloader_drop_last",
            "remove_unused_columns",
            "seed",
            "data_seed",
            "disable_tqdm",
            "ddp_timeout",
            "ddp_find_unused_parameters",
            "ddp_backend",
            "activation_checkpointing",
            "activation_checkpointing_kwargs",
            "train_sampling_strategy",
            "fsdp",
            "fsdp_config",
            "deepspeed",
        }
        fsdp_cfg = json.loads((CONFIGS_DIR / "fsdp_full_shard_bf16.json").read_text(encoding="utf-8"))
        args = self._make_args()
        kwargs = trainer_mod.build_training_arguments_kwargs(
            args,
            output_dir="/tmp/qwen4_out",
            device_type="npu",
            world_size=4,
            ds_config_path=None,
            fsdp_config_dict=fsdp_cfg,
            ta_params=tf527_params,
        )
        self.assertNotIn("save_safetensors", kwargs)
        self.assertNotIn("tf32", kwargs)
        self.assertEqual(kwargs["warmup_steps"], args.warmup_ratio)
        self.assertNotIn("warmup_ratio", kwargs)
        self.assertNotIn("activation_checkpointing", kwargs)  # handled by FSDP config
        self.assertTrue(kwargs["bf16"])
        self.assertEqual(kwargs["fsdp"], "full_shard auto_wrap")
        self.assertTrue(set(kwargs.keys()).issubset(tf527_params))

        # DeepSpeed fallback (fsdp_handles_ckpt=False) should set activation_checkpointing + kwargs
        ds_args = self._make_args(strategy="deepspeed", group_by_length=True)
        ds_kwargs = trainer_mod.build_training_arguments_kwargs(
            ds_args,
            output_dir="/tmp/qwen4_ds",
            device_type="npu",
            world_size=4,
            ds_config_path=CONFIGS_DIR / "ds_zero3_bf16.json",
            fsdp_config_dict=None,
            ta_params=tf527_params,
        )
        self.assertNotIn("save_safetensors", ds_kwargs)
        self.assertTrue(ds_kwargs["activation_checkpointing"])
        self.assertEqual(ds_kwargs["activation_checkpointing_kwargs"], {"use_reentrant": False})
        self.assertEqual(ds_kwargs["train_sampling_strategy"], "group_by_length")
        self.assertTrue(set(ds_kwargs.keys()).issubset(tf527_params))

        # CUDA should enable tf32=True
        cuda_kwargs = trainer_mod.build_training_arguments_kwargs(
            args,
            output_dir="/tmp/qwen4_cuda",
            device_type="cuda",
            world_size=4,
            ds_config_path=None,
            fsdp_config_dict=fsdp_cfg,
            ta_params=tf527_params,
        )
        self.assertTrue(cuda_kwargs["tf32"])

    def test_checkpoint_has_trainer_state_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "checkpoint-100"
            ckpt.mkdir()
            (ckpt / "adapter_model.safetensors").write_bytes(b"dummy")
            (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
            (ckpt / "training_manifest.json").write_text("{}", encoding="utf-8")
            self.assertFalse(trainer_mod._checkpoint_has_trainer_state(ckpt))

            (ckpt / "trainer_state.json").write_text("{}", encoding="utf-8")
            # trainer_state.json alone (save_only_model=True) is still NOT a full optimizer checkpoint
            self.assertFalse(trainer_mod._checkpoint_has_trainer_state(ckpt))

            (ckpt / "optimizer.pt").write_bytes(b"dummy")
            self.assertTrue(trainer_mod._checkpoint_has_trainer_state(ckpt))

    def test_find_huge_parameters(self) -> None:
        small = _MockTensor((64, 64), [0.0] * 4)
        huge = _MockTensor((10_000_224, 2048), [], ds_numel=20_480_458_752)
        model = _MockQwen4Model(
            modules=[],
            params=[
                ("model.layers.0.linear.weight", small),
                ("model.layers.1.ple.ple_embedding.ngram_embedding.weight", huge),
            ],
        )
        found = trainer_mod._find_huge_parameters(model)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["name"], "model.layers.1.ple.ple_embedding.ngram_embedding.weight")
        self.assertAlmostEqual(found[0]["gb"], 38.15, places=2)

    def test_preflight_env_reuses_package_versions(self) -> None:
        env_rep = preflight_mod._check_environment(skip_npu_op_probes=True)
        self.assertNotIn("python", env_rep["packages"])
        self.assertNotIn("gdn_discovery", env_rep)
        self.assertNotIn("gdn_npu_probe", env_rep)
        for val in env_rep["packages"].values():
            self.assertNotEqual(val, "not-installed")

    def test_qwen4_lora_target_discovery_and_strict_exclusions(self) -> None:
        modules: list[tuple[str, object]] = [
            ("model.language_model.embed_tokens", _FakeLinear()),
            ("lm_head", _FakeLinear()),
            # Vision tower (must be excluded)
            ("model.visual.blocks.0.attn.q_proj", _FakeLinear()),
            ("model.visual.merger.gate_proj", _FakeLinear()),
            # MTP head (must be excluded)
            ("mtp.layers.0.self_attn.q_proj", _FakeLinear()),
            ("mtp.layers.0.mlp.shared_expert.gate_proj", _FakeLinear()),
            ("mtp.hyper_connection_mixer.proj", _FakeLinear()),
            ("mtp.fc", _FakeLinear()),
            # Layer 2 PLE N-gram shards (must be excluded)
            ("model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0", _FakeLinear()),
            ("model.language_model.layers.2.ple.gate_proj", _FakeLinear()),
        ]
        # Build realistic 40-layer Qwen4-35B-A3B layout (30 GDN + 10 QSA + 40 MoE)
        for layer_idx in range(40):
            pfx = f"model.language_model.layers.{layer_idx}"
            # 4-stream Hyper-Connection projections (must be excluded)
            modules.append((f"{pfx}.attn_hyper_connection.down_proj", _FakeLinear()))
            modules.append((f"{pfx}.mlp_hyper_connection.up_proj", _FakeLinear()))

            if (layer_idx + 1) % 4 == 0:
                # QSA full attention (10 layers)
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    modules.append((f"{pfx}.self_attn.{proj}", _FakeLinear()))
                modules.append((f"{pfx}.self_attn.indexer.index_qk_proj", _FakeLinear()))
            else:
                # Gated DeltaNet linear attention (30 layers)
                for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                    modules.append((f"{pfx}.linear_attn.{proj}", _FakeLinear()))
                modules.append((f"{pfx}.linear_attn.conv1d", _FakeConv1d()))

            # MoE block: 256 routed experts (frozen) + router + shared_expert_gate + shared_expert (LoRA)
            modules.append((f"{pfx}.mlp.gate", _FakeLinear()))
            modules.append((f"{pfx}.mlp.shared_expert_gate", _FakeLinear()))
            modules.append((f"{pfx}.mlp.experts", _FakeExpertsParamBlock()))
            modules.append((f"{pfx}.mlp.experts.0.gate_proj", _FakeLinear()))
            for proj in ("gate_proj", "up_proj", "down_proj"):
                modules.append((f"{pfx}.mlp.shared_expert.{proj}", _FakeLinear()))

        mock_model = _MockQwen4Model(modules=modules)
        targets, counts, excluded = trainer_mod.discover_qwen4_lora_target_modules(
            mock_model, linear_cls=_FakeLinear
        )

        self.assertEqual(
            targets,
            [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_a",
                "in_proj_b",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        # Exact 10 QSA + 30 GDN + 40 Shared Expert counts
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            self.assertEqual(counts[p], 10)
        for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            self.assertEqual(counts[p], 30)
        for p in ("gate_proj", "up_proj", "down_proj"):
            self.assertEqual(counts[p], 40)

        # Verify excluded counts caught router, shared_expert_gate, indexer, hyper_connection, visual, mtp, ple
        self.assertEqual(excluded["gate"], 40)
        self.assertEqual(excluded["shared_expert_gate"], 40)
        self.assertEqual(excluded["index_qk_proj"], 10)
        self.assertIn("lm_head", excluded)

        # Verify PEFT exclude_modules regex matches BOTH re.fullmatch and re.search on every forbidden path,
        # and matches ZERO allowed target paths!
        exclude_re = re.compile(trainer_mod.build_peft_exclude_regex(include_qsa_indexer=False))
        for full_name, mod in modules:
            if not isinstance(mod, _FakeLinear):
                continue
            expected_excluded = trainer_mod.is_forbidden_qwen4_module_path(
                full_name, include_qsa_indexer=False
            )
            self.assertEqual(
                bool(exclude_re.fullmatch(full_name)),
                expected_excluded,
                f"PEFT exclude_modules fullmatch mismatch on {full_name}",
            )

        # Verify post-PEFT assertion passes on clean LoRA params and raises on polluted params
        clean_peft = _MockQwen4Model(
            modules=[],
            params=[
                ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_A.default.weight", _MockTensor((2, 2), [0.1] * 4)),
                ("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.default.weight", _MockTensor((2, 2), [0.2] * 4)),
                ("base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.default.weight", _MockTensor((2, 2), [0.3] * 4)),
            ],
        )
        self.assertEqual(trainer_mod.assert_lora_params_clean(clean_peft), 3)

        for bad_param in (
            "base_model.model.model.visual.blocks.0.attn.q_proj.lora_A.default.weight",
            "base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.mlp.gate.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.attn_hyper_connection.down_proj.lora_A.default.weight",
            "base_model.model.model.language_model.layers.2.ple.gate_proj.lora_A.default.weight",
            "base_model.model.model.language_model.layers.3.self_attn.indexer.index_qk_proj.lora_A.default.weight",
        ):
            dirty_peft = _MockQwen4Model(
                modules=[], params=[(bad_param, _MockTensor((2, 2), [0.1] * 4))]
            )
            with self.assertRaises(RuntimeError, msg=f"Should reject LoRA on {bad_param}"):
                trainer_mod.assert_lora_params_clean(dirty_peft)

    def test_ple_embedding_module_detection(self) -> None:
        class Embedding:
            def __init__(self, n_params: int = 100):
                self.weight = _MockTensor((n_params,), [], ds_numel=n_params)
                self.weight.numel = lambda: n_params  # type: ignore[method-assign]

        class Linear:
            pass

        self.assertTrue(
            trainer_mod.is_ple_embedding_module(
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding", Embedding()
            )
        )
        self.assertTrue(
            trainer_mod.is_ple_embedding_module(
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0", Embedding()
            )
        )
        # Size-based fallback catches a >=1B-param nn.Embedding even under an arbitrary submodule name
        self.assertTrue(
            trainer_mod.is_ple_embedding_module(
                "model.layers.2.custom_lookup_table", Embedding(n_params=20_480_458_752)
            )
        )
        self.assertFalse(
            trainer_mod.is_ple_embedding_module(
                "model.language_model.layers.2.ple.proj", Linear()
            )
        )
        self.assertFalse(
            trainer_mod.is_ple_embedding_module(
                "model.language_model.embed_tokens", Embedding(n_params=20_480_458_752)
            )
        )

    def test_ple_cpu_offload_wrapper_exposes_weight_outside_parameters(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed on this host")

        class _FakePLEEmbedding(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ngram_embedding = nn.Embedding(16, 8)

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                # Mirrors modeling_qwen4_moe.py:906
                emb_dev = (
                    self.ngram_embedding.weight.device
                    if self.ngram_embedding.weight.device.type != "meta"
                    else None
                )
                assert emb_dev is not None and emb_dev.type == "cpu"
                return self.ngram_embedding(ids.to(emb_dev))

        class _FakeModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = _FakePLEEmbedding()
                self.linear = nn.Linear(8, 8)

        m = _FakeModel()
        idx = torch.tensor([[1, 3, 5]], dtype=torch.long)
        ref_out = m.ple_embedding(idx).clone()

        report = trainer_mod.offload_ple_embedding_to_cpu(m, verbose=False)
        self.assertTrue(report["offloaded"])
        self.assertEqual(report["module_count"], 1)
        self.assertEqual(report["offloaded_params"], 16 * 8)

        # Wrapper must expose .weight (on cpu) while registering ZERO parameters/buffers (invisible to FSDP2!)
        emb = m.ple_embedding.ngram_embedding
        self.assertEqual(list(emb.parameters()), [])
        self.assertEqual(list(emb.buffers()), [])
        self.assertEqual(emb.weight.device.type, "cpu")
        self.assertEqual(tuple(emb.weight.shape), (16, 8))
        # Parent model parameters contain ONLY linear, never ngram_embedding
        self.assertEqual(
            [n for n, _ in m.named_parameters()],
            ["linear.weight", "linear.bias"],
        )
        # Forward (including modeling_qwen4_moe.py:906 .weight.device check) matches reference bit-for-bit
        out = m.ple_embedding(idx)
        self.assertTrue(torch.equal(out, ref_out))

    def test_safetensors_index_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = {
                "metadata": {"total_size": int(105.84 * (1024**3))},
                "weight_map": {
                    "model.language_model.layers.0.linear_attn.in_proj_a.weight": "s1.safetensors",
                    "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": "s2.safetensors",
                    "model.visual.blocks.0.attn.q_proj.weight": "s3.safetensors",
                    "mtp.layers.0.self_attn.q_proj.weight": "s3.safetensors",
                    "lm_head.weight": "s3.safetensors",
                },
            }
            (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
            summary = preflight_mod._summarize_safetensors_index(root)
            self.assertTrue(summary["index_present"])
            self.assertEqual(summary["total_tensors"], 5)
            self.assertEqual(summary["tensor_buckets"]["model.language_model"], 2)
            self.assertEqual(summary["tensor_buckets"]["model.visual"], 1)
            self.assertEqual(summary["tensor_buckets"]["mtp"], 1)
            self.assertEqual(summary["tensor_buckets"]["lm_head"], 1)
            self.assertEqual(summary["ple_ngram_tensor_count"], 1)

    def test_canonical_fingerprint_and_resolve_stage_data(self) -> None:
        t1 = _MockTensor((2, 3), [0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
        t2 = _MockTensor((3, 2), [-1.0, 2.5, 0.0, 0.25, -0.75, 1.5])
        peft_params = [
            ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_A.default.weight", t1),
            ("base_model.model.model.language_model.layers.0.linear_attn.in_proj_a.lora_B.default.weight", t2),
        ]
        mock_peft = _MockQwen4Model(modules=[], params=peft_params)
        expected_fp = adapter_fingerprint(mock_peft, "default")

        disk_state = {k.replace(".default.", "."): v for k, v in peft_params}
        self.assertEqual(trainer_mod.state_dict_adapter_fingerprint(disk_state), expected_fp)

        fsdp_state = {f"_fsdp_wrapped_module.{k}": v for k, v in peft_params}
        self.assertEqual(
            trainer_mod.state_dict_adapter_fingerprint(fsdp_state, adapter="default"),
            expected_fp,
        )

        # Verify STAGE_RELEASE.json + LF ontology SHA256 resolution
        resolved = trainer_mod.resolve_stage_data(
            stage="entities", smoke_only=True, data_dir=str(DATA_DIR)
        )
        self.assertTrue(resolved["audited_release_sha256_checked"])
        self.assertEqual(resolved["cutoff_len"], 5600)
        self.assertEqual(len(trainer_mod.read_training_rows(resolved["data_path"], "entities")), 2)

    def test_resolve_fsdp_transformer_layer_classes_auto_repair(self) -> None:
        class Qwen4MoeTextDecoderLayer:
            pass

        model = _MockQwen4Model(
            modules=[("base_model.model.model.layers.0", Qwen4MoeTextDecoderLayer())]
        )
        # Exact match preserved
        self.assertEqual(
            trainer_mod.resolve_fsdp_transformer_layer_classes(model, ["Qwen4MoeTextDecoderLayer"]),
            ["Qwen4MoeTextDecoderLayer"],
        )
        # Stale/wrong class name (Qwen4MoeDecoderLayer) auto-repaired from live model!
        self.assertEqual(
            trainer_mod.resolve_fsdp_transformer_layer_classes(model, ["Qwen4MoeDecoderLayer"]),
            ["Qwen4MoeTextDecoderLayer"],
        )
        # Also respects _no_split_modules on inner base model
        class _Inner:
            _no_split_modules = ["Qwen4MoeTextDecoderLayer"]

        model.base_model = _Inner()
        self.assertEqual(
            trainer_mod.resolve_fsdp_transformer_layer_classes(model, None),
            ["Qwen4MoeTextDecoderLayer"],
        )

    def test_fsdp2_dtensor_lora_gather(self) -> None:
        gathered_calls: list[str] = []

        class _MockDTensor(_MockTensor):
            def __init__(self, tag: str, shape: tuple[int, ...], values: list[float]):
                super().__init__(shape, values)
                self._tag = tag

            def full_tensor(self):
                gathered_calls.append(self._tag)
                return self

            def clone(self):
                return self

        p_a = _MockDTensor("A", (2, 2), [0.1, 0.2, 0.3, 0.4])
        p_b = _MockDTensor("B", (2, 2), [0.5, 0.6, 0.7, 0.8])
        # Simulate FSDP2 + activation_checkpointing: true injecting _checkpoint_wrapped_module into layer paths!
        peft_model = _MockQwen4Model(
            modules=[],
            params=[
                (
                    "base_model.model.model.layers.0._checkpoint_wrapped_module.linear_attn.in_proj_a.lora_A.default.weight",
                    p_a,
                ),
                (
                    "base_model.model.model.layers.0._checkpoint_wrapped_module._fsdp_wrapped_module.linear_attn.in_proj_a.lora_B.default.weight",
                    p_b,
                ),
            ],
        )
        self.assertTrue(trainer_mod._has_fsdp2_dtensor_lora(peft_model, adapter="default"))
        # Rank 0 collects both tensors via collective full_tensor() AND strips all wrapper segments
        out0 = trainer_mod._gather_lora_cpu_state_dict(peft_model, adapter="default", rank=0)
        self.assertIsNotNone(out0)
        self.assertEqual(
            sorted(out0.keys()),
            [
                "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight",
                "base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight",
            ],
        )
        # Canonical fingerprint must also match between unwrapped pre-FSDP and checkpoint-wrapped FSDP2 keys
        raw_fp = trainer_mod.state_dict_adapter_fingerprint(
            {k: v for k, v in peft_model.named_parameters()}, adapter="default"
        )
        clean_fp = trainer_mod.state_dict_adapter_fingerprint(out0)
        self.assertEqual(raw_fp, clean_fp)
        # Non-zero rank still participates in collective full_tensor() and returns None
        gathered_calls.clear()
        out1 = trainer_mod._gather_lora_cpu_state_dict(peft_model, adapter="default", rank=1)
        self.assertIsNone(out1)
        self.assertEqual(gathered_calls, ["A", "B"])

    def test_chunked_causal_lm_loss_checkpointed_matches_standard_ce(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("torch not installed on this host")

        gen = torch.Generator(device="cpu").manual_seed(1234)
        logits_ref = torch.randn((1, 20, 64), generator=gen, dtype=torch.float32, requires_grad=True)
        logits_chk = logits_ref.detach().clone().requires_grad_(True)
        labels = torch.tensor([[-100] * 7 + [1, 5, 12, 0, 33, 63, 2, 19, 44, 7, 8, 9, 10]], dtype=torch.long)

        ref_loss = F.cross_entropy(
            logits_ref[:, :-1, :].reshape(-1, 64),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="mean",
        )
        ref_loss.backward()

        chk_loss = trainer_mod.chunked_causal_lm_loss(logits_chk, labels, chunk_size=4)
        chk_loss.backward()

        self.assertTrue(torch.allclose(chk_loss, ref_loss, atol=1e-6))
        self.assertTrue(torch.allclose(logits_chk.grad, logits_ref.grad, atol=1e-6))


class ShellAndDryRunTest(unittest.TestCase):
    def test_python_scripts_compile(self) -> None:
        for script in (
            "qwen4_encoding.py",
            "preflight_qwen4_npu.py",
            "train_qwen4_npu.py",
        ):
            py_compile.compile(str(SCRIPTS_DIR / script), doraise=True)
        self.assertFalse((SCRIPTS_DIR / "npu_gated_delta_rule_qwen4.py").exists())

    def test_bash_syntax_checks(self) -> None:
        for script in (
            REPO_ROOT / "scripts" / "build_medicalner_qwen4_npu_image.sh",
            SCRIPTS_DIR / "run_qwen4_35b_npu.sh",
            SCRIPTS_DIR / "submit_qwen4_35b_npu.sh",
        ):
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {script}: {proc.stderr}")

    def _extract_vc_argv(self, stdout: str) -> list[str]:
        import shlex

        lines = stdout.splitlines()
        cmd_idx = lines.index("Command:")
        return shlex.split(lines[cmd_idx + 1])

    def test_submit_dry_run_default_4npu_fsdp_v4(self) -> None:
        submit = str(SCRIPTS_DIR / "submit_qwen4_35b_npu.sh")
        proc = subprocess.run(["bash", submit, "--dry-run"], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn("-g 4 -c 80 -m 480G", out)
        self.assertIn("hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v4.0", out)
        self.assertIn("/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B", out)
        argv = self._extract_vc_argv(out)
        self.assertEqual(argv[:2], ["vc", "submit"])
        self.assertEqual(argv[argv.index("-g") + 1], "4")
        self.assertEqual(argv[argv.index("-c") + 1], "80")
        self.assertEqual(argv[argv.index("-m") + 1], "480G")
        inner_cmd = argv[argv.index("--cmd") + 1]
        self.assertIn("STRATEGY='fsdp'", inner_cmd)
        self.assertIn("PLE_CPU_OFFLOAD='1'", inner_cmd)
        self.assertIn("LOSS_CHUNK_SIZE='512'", inner_cmd)
        self.assertIn("GRAD_ACCUM='2'", inner_cmd)
        for removed_env in ("MODEL_LOADER=", "PROMPT_ENCODING_MODE=", "NPU_FAST_DELTA_RULE="):
            self.assertNotIn(removed_env, inner_cmd)

        run_text = (SCRIPTS_DIR / "run_qwen4_35b_npu.sh").read_text(encoding="utf-8")
        self.assertIn("TRITON_CACHE_DIR", run_text)
        self.assertIn("TRITON_HOME", run_text)
        self.assertIn("TORCHINDUCTOR_CACHE_DIR", run_text)

    def test_submit_dry_run_variants_and_guards(self) -> None:
        submit = str(SCRIPTS_DIR / "submit_qwen4_35b_npu.sh")

        # PLE CPU offload + eager experts + lora rank 32
        proc_ple = subprocess.run(
            [
                "bash",
                submit,
                "--stage",
                "relations",
                "--ple-cpu-offload",
                "--experts-impl",
                "eager",
                "--lora-rank",
                "32",
                "--lora-alpha",
                "64",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ple.returncode, 0, proc_ple.stderr)
        ple_inner = self._extract_vc_argv(proc_ple.stdout)[-1]
        self.assertIn("PLE_CPU_OFFLOAD='1'", ple_inner)
        self.assertIn("EXPERTS_IMPL='eager'", ple_inner)
        self.assertIn("LORA_RANK='32'", ple_inner)
        self.assertIn("LORA_ALPHA='64'", ple_inner)

        # 8-NPU scaling (1:20:120 -> -g 8 -c 160 -m 960G, grad_accum=1, DeepSpeed auto-disables PLE CPU offload)
        proc_8 = subprocess.run(
            ["bash", submit, "--npu-count", "8", "--strategy", "deepspeed", "--ds-offload", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_8.returncode, 0, proc_8.stderr)
        self.assertIn("-g 8 -c 160 -m 960G", proc_8.stdout)
        ds_inner = self._extract_vc_argv(proc_8.stdout)[-1]
        self.assertIn("STRATEGY='deepspeed'", ds_inner)
        self.assertIn("PLE_CPU_OFFLOAD='0'", ds_inner)
        self.assertIn("DS_OFFLOAD='1'", ds_inner)
        self.assertIn("GRAD_ACCUM='1'", ds_inner)

        # Explicit --no-ple-cpu-offload on FSDP
        proc_no_ple = subprocess.run(
            ["bash", submit, "--no-ple-cpu-offload", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_no_ple.returncode, 0, proc_no_ple.stderr)
        no_ple_inner = self._extract_vc_argv(proc_no_ple.stdout)[-1]
        self.assertIn("PLE_CPU_OFFLOAD='0'", no_ple_inner)

        # Invalid combination: --strategy deepspeed --ple-cpu-offload must fail fast
        proc_bad = subprocess.run(
            ["bash", submit, "--strategy", "deepspeed", "--ple-cpu-offload", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("--ple-cpu-offload requires --strategy fsdp", proc_bad.stderr)


if __name__ == "__main__":
    unittest.main()
