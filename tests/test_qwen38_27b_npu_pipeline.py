"""Unit and CLI dry-run tests for the Qwen3.8-27B 4x Ascend 910B training pipeline.

Designed to run cleanly with ``python3 -m unittest`` even on CPU hosts without
``torch``, ``transformers``, or ``pytest`` installed.
"""
from __future__ import annotations

from array import array
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = REPO_ROOT / "agent"
EXP_DIR = REPO_ROOT / "experiments" / "qwen38_27b_schema1115_two_stage"
SCRIPTS_DIR = EXP_DIR / "scripts"
CONFIGS_DIR = EXP_DIR / "configs"
DATA_DIR = REPO_ROOT / "data" / "schema1115_two_stage" / "merged_with_gpt62_1000"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generative.train import adapter_fingerprint
import train_qwen38_npu as trainer_mod


class _MockNumpyArray:
    def __init__(self, values: list[float]):
        self._buf = array("f", values)

    def tobytes(self) -> bytes:
        return self._buf.tobytes()


class _MockTensor:
    """Minimal tensor double compatible with both adapter_fingerprint and state_dict_adapter_fingerprint."""

    def __init__(self, shape: tuple[int, ...], values: list[float], *, ds_numel: int | None = None, requires_grad: bool = True):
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


class _MockHybridQwenModel:
    def __init__(self, modules: list[tuple[str, object]], params: list[tuple[str, _MockTensor]] | None = None):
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


class DockerAndConfigsTest(unittest.TestCase):
    def test_requirements_npu_v3(self) -> None:
        req_path = REPO_ROOT / "docker" / "requirements-npu.txt"
        lines = [
            line.strip()
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for expected in (
            "transformers>=5.3.0,<6.0.0",
            "tokenizers>=0.22.0",
            "huggingface-hub>=1.0.0",
            "peft>=0.18.0,<0.22.0",
            "accelerate>=1.10.0,<1.16.0",
            "safetensors>=0.7.0",
            "deepspeed>=0.16.0",
            "datasets>=2.16.0,<4.0.0",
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
            self.assertNotIn(pkg_name, forbidden_prefixes, f"Forbidden base/CUDA package in requirements-npu.txt: {line}")

    def test_dockerfile_v3_legacy_builder_safe(self) -> None:
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("FROM hub.szaic.com/sjtu-base/sjtu_base-pytorch-for-ascend:cann8.2rc1-torch2.6.0-py3.10", dockerfile)
        self.assertIn("DS_BUILD_OPS=0", dockerfile)
        self.assertIn("base-constraints.txt", dockerfile)
        self.assertIn("npu_flash_attn.py", dockerfile)
        self.assertIn("Qwen3_5ForCausalLM", dockerfile)
        self.assertNotIn("<<EOF", dockerfile)
        self.assertNotIn("<<'EOF'", dockerfile)

    def test_build_script_defaults_to_v3_0(self) -> None:
        script = (REPO_ROOT / "scripts" / "build_medicalner_qwen3_npu_image.sh").read_text(encoding="utf-8")
        self.assertIn('IMAGE_TAG="${IMAGE_TAG:-v3.0}"', script)

    def test_deepspeed_and_fsdp_json_configs(self) -> None:
        ds = json.loads((CONFIGS_DIR / "ds_zero3_bf16.json").read_text(encoding="utf-8"))
        self.assertTrue(ds["bf16"]["enabled"])
        self.assertEqual(ds["zero_optimization"]["stage"], 3)
        self.assertTrue(ds["zero_optimization"]["overlap_comm"])
        self.assertTrue(ds["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"])
        self.assertEqual(ds["train_batch_size"], "auto")
        self.assertEqual(ds["train_micro_batch_size_per_gpu"], "auto")
        self.assertEqual(ds["gradient_accumulation_steps"], "auto")
        self.assertNotIn("offload_optimizer", ds["zero_optimization"])
        self.assertNotIn("optimizer", ds)

        ds_offload = json.loads((CONFIGS_DIR / "ds_zero3_offload_bf16.json").read_text(encoding="utf-8"))
        self.assertEqual(ds_offload["zero_optimization"]["stage"], 3)
        self.assertEqual(
            ds_offload["zero_optimization"]["offload_optimizer"],
            {"device": "cpu", "pin_memory": True},
        )
        self.assertFalse(ds_offload["zero_force_ds_cpu_optimizer"])
        self.assertTrue(ds_offload["zero_allow_untested_optimizer"])

        fsdp = json.loads((CONFIGS_DIR / "fsdp_full_shard_bf16.json").read_text(encoding="utf-8"))
        self.assertTrue(fsdp["limit_all_gathers"])
        self.assertTrue(fsdp["activation_checkpointing"])
        self.assertTrue(fsdp["sync_module_states"])
        self.assertTrue(fsdp["cpu_ram_efficient_loading"])
        self.assertTrue(fsdp["use_orig_params"])


class TrainerLogicTest(unittest.TestCase):
    def _make_args(self, **overrides):
        parser = trainer_mod.build_arg_parser()
        base = parser.parse_args(
            [
                "--stage",
                "entities",
                "--data-dir",
                str(DATA_DIR),
                "--output-dir",
                "/tmp/qwen38_test_out",
            ]
        )
        for k, v in overrides.items():
            setattr(base, k, v)
        return base

    def test_validate_arguments(self) -> None:
        args = self._make_args()
        trainer_mod.validate_arguments(args)
        self.assertEqual(args.learning_rate, 5e-5)
        self.assertEqual(args.epochs, 2.0)
        self.assertEqual(args.gradient_accumulation, 2)
        self.assertEqual(args.max_length, 5600)
        self.assertFalse(args.group_by_length)

        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(quantization_bit=4))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(epochs=1.5, smoke_only=False))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(max_steps=2, smoke_only=False))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(strategy="fsdp", deepspeed="ds.json"))
        with self.assertRaises(ValueError):
            trainer_mod.validate_arguments(self._make_args(data_dir=None, data="x.jsonl", data_sha256=None))

    def test_lf_normalized_ontology_matches_stage_release(self) -> None:
        release = json.loads((DATA_DIR / "STAGE_RELEASE.json").read_text(encoding="utf-8"))
        ont_path = AGENT_DIR / "kg_agent" / "ontology.json"
        self.assertEqual(
            trainer_mod.normalized_lf_sha256(ont_path),
            release["ontology_sha256"],
        )
        self.assertEqual(
            release["ontology_sha256"],
            "496a2208a235563d8f5346d182a15212d54df05010950f68904c9d4af4d6200f",
        )

    def test_resolve_stage_data_and_smoke_rows(self) -> None:
        for stage, expected_count, expected_variant in (
            ("entities", 2, "short_source_complete_windows"),
            ("relations", 3, "short_canonical"),
        ):
            resolved = trainer_mod.resolve_stage_data(
                stage=stage,
                smoke_only=True,
                data_dir=str(DATA_DIR),
            )
            self.assertTrue(resolved["audited_release_sha256_checked"])
            self.assertEqual(resolved["cutoff_len"], 5600)
            rows = trainer_mod.read_training_rows(resolved["data_path"], stage)
            self.assertEqual(len(rows), expected_count)
            self.assertEqual(rows[0]["variant"], expected_variant)

        with self.assertRaises(ValueError):
            trainer_mod.resolve_stage_data(
                stage="entities",
                smoke_only=True,
                data_dir=str(DATA_DIR),
                data_sha256="0" * 64,
            )

    def test_dynamic_lora_target_discovery_hybrid_model(self) -> None:
        mock_model = _MockHybridQwenModel(
            modules=[
                ("model.embed_tokens", _FakeLinear()),
                ("model.layers.0.linear_attn.in_proj_qkv", _FakeLinear()),
                ("model.layers.0.linear_attn.in_proj_z", _FakeLinear()),
                ("model.layers.0.linear_attn.in_proj_ba", _FakeLinear()),
                ("model.layers.0.linear_attn.conv1d", _FakeConv1d()),
                ("model.layers.0.linear_attn.out_proj", _FakeLinear()),
                ("model.layers.0.mlp.gate_proj", _FakeLinear()),
                ("model.layers.0.mlp.up_proj", _FakeLinear()),
                ("model.layers.0.mlp.down_proj", _FakeLinear()),
                ("model.layers.3.self_attn.q_proj", _FakeLinear()),
                ("model.layers.3.self_attn.k_proj", _FakeLinear()),
                ("model.layers.3.self_attn.v_proj", _FakeLinear()),
                ("model.layers.3.self_attn.o_proj", _FakeLinear()),
                ("model.layers.3.mlp.gate_proj", _FakeLinear()),
                ("model.layers.3.mlp.up_proj", _FakeLinear()),
                ("model.layers.3.mlp.down_proj", _FakeLinear()),
                ("visual.blocks.0.attn.q_proj", _FakeLinear()),
                ("lm_head", _FakeLinear()),
            ]
        )
        targets, counts = trainer_mod.discover_lora_target_modules(mock_model, linear_cls=_FakeLinear)
        self.assertEqual(
            targets,
            [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "in_proj_qkv",
                "in_proj_z",
                "in_proj_ba",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        # Visual q_proj must NOT be counted; only text layer 3 q_proj = 1
        self.assertEqual(counts["q_proj"], 1)
        self.assertEqual(counts["gate_proj"], 2)
        self.assertNotIn("in_proj_qkvz", counts)
        self.assertNotIn("lm_head", counts)

        empty_model = _MockHybridQwenModel(modules=[("lm_head", _FakeLinear())])
        with self.assertRaises(RuntimeError):
            trainer_mod.discover_lora_target_modules(empty_model, linear_cls=_FakeLinear)

    def test_canonical_safetensors_fingerprint_matches_adapter_fingerprint(self) -> None:
        t1 = _MockTensor((2, 3), [0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
        t2 = _MockTensor((3, 2), [-1.0, 2.5, 0.0, 0.25, -0.75, 1.5])
        t3 = _MockTensor((2, 2), [0.125, 0.25, 0.5, 1.0])
        t4 = _MockTensor((2, 2), [0.0, 0.0, 0.0, 0.0])

        peft_params = [
            ("base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.default.weight", t1),
            ("base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.default.weight", t2),
            ("base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight", t3),
            ("base_model.model.model.layers.3.self_attn.q_proj.lora_B.default.weight", t4),
            ("base_model.model.model.layers.3.self_attn.q_proj.base_layer.weight", _MockTensor((2, 2), [1, 2, 3, 4], requires_grad=False)),
        ]
        mock_peft = _MockHybridQwenModel(modules=[], params=peft_params)
        expected_fp = adapter_fingerprint(mock_peft, "default")

        # Disk safetensors keys (PEFT strips `.default.`)
        disk_state = {
            k.replace(".default.", "."): v for k, v in peft_params if "lora_" in k
        }
        disk_fp = trainer_mod.state_dict_adapter_fingerprint(disk_state)
        self.assertEqual(disk_fp, expected_fp)

        # DeepSpeed / DDP wrapped keys (`module.` prefix)
        wrapped_state = {f"module.{k}": v for k, v in peft_params if "lora_" in k}
        wrapped_fp = trainer_mod.state_dict_adapter_fingerprint(wrapped_state, adapter="default")
        self.assertEqual(wrapped_fp, expected_fp)

    def test_effective_grad_accum(self) -> None:
        self.assertEqual(trainer_mod.effective_grad_accum(4, 1, 8), 2)
        self.assertEqual(trainer_mod.effective_grad_accum(2, 1, 8), 4)
        self.assertEqual(trainer_mod.effective_grad_accum(1, 1, 8), 8)
        self.assertEqual(trainer_mod.effective_grad_accum(8, 1, 8), 1)
        self.assertEqual(trainer_mod.effective_grad_accum(16, 1, 8), 1)
        with self.assertRaises(ValueError):
            trainer_mod.effective_grad_accum(0, 1, 8)

    def test_rank0_write_json_guard_and_zero3_param_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "manifest.json"
            self.assertFalse(trainer_mod.write_json(out_file, {"ok": True}, rank=1))
            self.assertFalse(out_file.exists())
            self.assertTrue(trainer_mod.write_json(out_file, {"ok": True}, rank=0))
            self.assertTrue(out_file.is_file())
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), {"ok": True})

        # Simulate ZeRO-3 partitioned base tensor (local numel=0, ds_numel=1000) + LoRA param
        zero3_model = _MockHybridQwenModel(
            modules=[],
            params=[
                ("base.weight", _MockTensor((0,), [], ds_numel=1000, requires_grad=False)),
                ("lora_A.weight", _MockTensor((0,), [], ds_numel=32, requires_grad=True)),
            ],
        )
        trainable, total = trainer_mod.count_model_parameters(zero3_model)
        self.assertEqual(trainable, 32)
        self.assertEqual(total, 1032)

    def test_chunked_loss_distributed_scale_and_factory(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        # 4-NPU torchrun (n_gpu=1 per process, num_processes=4, TP=1) with average_tokens_across_devices=True
        trainer_4npu = SimpleNamespace(
            args=SimpleNamespace(average_tokens_across_devices=True, n_gpu=1),
            accelerator=SimpleNamespace(num_processes=4),
            get_tp_size=lambda: 1,
        )
        self.assertEqual(trainer_mod.distributed_loss_scale(trainer_4npu, num_items_in_batch=512), 4)
        self.assertEqual(trainer_mod.distributed_loss_scale(trainer_4npu, num_items_in_batch=None), 1)

        # Disabled average_tokens_across_devices -> no extra scaling
        trainer_no_avg = SimpleNamespace(
            args=SimpleNamespace(average_tokens_across_devices=False, n_gpu=1),
            accelerator=SimpleNamespace(num_processes=4),
        )
        self.assertEqual(trainer_mod.distributed_loss_scale(trainer_no_avg, num_items_in_batch=512), 1)

        # Tensor parallel TP=2 over 4 processes -> DP scale = 2
        trainer_tp2 = SimpleNamespace(
            args=SimpleNamespace(average_tokens_across_devices=True, n_gpu=1),
            accelerator=SimpleNamespace(num_processes=4),
            get_tp_size=lambda: 2,
        )
        self.assertEqual(trainer_mod.distributed_loss_scale(trainer_tp2, num_items_in_batch=512), 2)

        # make_chunked_compute_loss_func extracts logits from both object and dict outputs
        with self.assertRaises(ValueError):
            trainer_mod.make_chunked_compute_loss_func(0)
        loss_fn = trainer_mod.make_chunked_compute_loss_func(512)
        calls: list[tuple[object, object, int, object]] = []

        def _fake_chunked(logits, labels, chunk_size, *, num_items_in_batch=None):
            calls.append((logits, labels, chunk_size, num_items_in_batch))
            return 0.25

        with patch.object(trainer_mod, "chunked_causal_lm_loss", side_effect=_fake_chunked):
            self.assertEqual(loss_fn(SimpleNamespace(logits="L1"), "Y1", num_items_in_batch=100), 0.25)
            self.assertEqual(loss_fn({"logits": "L2"}, "Y2", num_items_in_batch=200), 0.25)
        self.assertEqual(calls, [("L1", "Y1", 512, 100), ("L2", "Y2", 512, 200)])


class ShellAndDryRunTest(unittest.TestCase):
    def test_python_scripts_compile(self) -> None:
        py_compile.compile(str(SCRIPTS_DIR / "train_qwen38_npu.py"), doraise=True)
        py_compile.compile(str(SCRIPTS_DIR / "preflight_qwen38_npu.py"), doraise=True)
        py_compile.compile(str(SCRIPTS_DIR / "npu_gated_delta_rule.py"), doraise=True)

    def test_bash_syntax_checks(self) -> None:
        for script in (
            REPO_ROOT / "scripts" / "build_medicalner_qwen3_npu_image.sh",
            SCRIPTS_DIR / "run_qwen38_27b_npu.sh",
            SCRIPTS_DIR / "submit_qwen38_27b_npu.sh",
        ):
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {script}: {proc.stderr}")

    def _extract_vc_argv(self, stdout: str) -> list[str]:
        import shlex

        lines = stdout.splitlines()
        cmd_idx = lines.index("Command:")
        return shlex.split(lines[cmd_idx + 1])

    def test_submit_dry_run_default_4npu(self) -> None:
        submit = str(SCRIPTS_DIR / "submit_qwen38_27b_npu.sh")
        proc = subprocess.run(
            ["bash", submit, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn("-g 4 -c 80 -m 480G", out)
        self.assertIn("hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v3.0", out)
        self.assertIn("/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B", out)
        self.assertIn("LR='5e-5'", out)
        argv = self._extract_vc_argv(out)
        self.assertEqual(argv[:2], ["vc", "submit"])
        self.assertIn("-g", argv)
        self.assertEqual(argv[argv.index("-g") + 1], "4")
        self.assertEqual(argv[argv.index("-c") + 1], "80")
        self.assertEqual(argv[argv.index("-m") + 1], "480G")
        inner_cmd = argv[argv.index("--cmd") + 1]
        self.assertIn("LR='5e-5'", inner_cmd)
        self.assertIn("GRAD_ACCUM='2'", inner_cmd)
        self.assertIn("STRATEGY='deepspeed'", inner_cmd)
        self.assertIn("DS_OFFLOAD='0'", inner_cmd)

    def test_submit_dry_run_entities_smoke_and_offload(self) -> None:
        submit = str(SCRIPTS_DIR / "submit_qwen38_27b_npu.sh")

        proc_smoke = subprocess.run(
            ["bash", submit, "--stage", "entities", "--smoke-only", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_smoke.returncode, 0, proc_smoke.stderr)
        smoke_argv = self._extract_vc_argv(proc_smoke.stdout)
        smoke_inner = smoke_argv[smoke_argv.index("--cmd") + 1]
        self.assertIn("STAGE='entities'", smoke_inner)
        self.assertIn("SMOKE_ONLY='1'", smoke_inner)
        self.assertIn("qwen38_27b_entities_smoke_", proc_smoke.stdout)

        proc_offload = subprocess.run(
            ["bash", submit, "--ds-offload", "--loss-chunk-size", "512", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_offload.returncode, 0, proc_offload.stderr)
        offload_argv = self._extract_vc_argv(proc_offload.stdout)
        offload_inner = offload_argv[offload_argv.index("--cmd") + 1]
        self.assertIn("DS_OFFLOAD='1'", offload_inner)
        self.assertIn("LOSS_CHUNK_SIZE='512'", offload_inner)

        proc_fsdp = subprocess.run(
            ["bash", submit, "--npu-count", "2", "--strategy", "fsdp", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_fsdp.returncode, 0, proc_fsdp.stderr)
        self.assertIn("-g 2 -c 40 -m 240G", proc_fsdp.stdout)
        fsdp_argv = self._extract_vc_argv(proc_fsdp.stdout)
        fsdp_inner = fsdp_argv[fsdp_argv.index("--cmd") + 1]
        self.assertIn("GRAD_ACCUM='4'", fsdp_inner)
        self.assertIn("STRATEGY='fsdp'", fsdp_inner)


if __name__ == "__main__":
    unittest.main()
