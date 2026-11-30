"""Full-source semantic SFT with observed exposure and untruncated targets.

Only the escaped semantic lines are learned. JSON is an artifact container,
never the model completion. This trainer does not certify silver completeness.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import time

from semantic.data import canonical, encode_row, sha, validate_row
from semantic.protocol import CONTRACT
from kg_agent.contracts import ONTOLOGY


def read_training_rows(path, stage):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty training release")
    seen, variants = set(), set()
    for row in rows:
        validate_row(row)
        if row["stage"] != stage or row["id"] in seen:
            raise ValueError("Mixed stages or duplicate training identity")
        seen.add(row["id"])
        variants.add(row["variant"])
    if len(variants) != 1:
        raise ValueError("Each experiment must declare one input/order variant")
    return rows


def validate_arguments(args):
    if args.epochs <= 0 or args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("Training counts must be positive")
    if args.max_steps != -1 and (not args.smoke_only or args.max_steps < 1):
        raise ValueError("Step-capped runs must be explicitly marked smoke-only")
    if not args.smoke_only and not float(args.epochs).is_integer():
        raise ValueError("Formal runs require a whole number of full dataset epochs")
    if not 0 < args.learning_rate < 1 or args.lora_rank < 1:
        raise ValueError("Invalid optimizer/adapter parameter")
    if args.max_length < 2 or not 0 <= args.dropout < 1:
        raise ValueError("Invalid length or dropout")
    if not args.smoke_only and not re.fullmatch(r"[a-f0-9]{64}", getattr(args, "data_sha256", None) or ""):
        raise ValueError("Formal training requires the audited release data SHA256")


def exposure_summary(rows, counts):
    seen = [counts.get(i, 0) for i in range(len(rows))]
    return {"rows": len(rows), "unique_rows_seen": sum(n > 0 for n in seen),
            "row_visits": sum(seen), "min_visits": min(seen), "max_visits": max(seen),
            "unique_source_groups_seen": len({r["group_id"] for i, r in enumerate(rows) if seen[i]}),
            "all_rows_seen": all(n > 0 for n in seen),
            "scope": "successful training_step calls, including gradient accumulation"}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical(value) + "\n")
    temporary.replace(path)


def train(args):
    validate_arguments(args)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file
    from train_sft import CausalCollator
    from generative.train import adapter_fingerprint
    from kg_agent.choice_backend import base_input_digest, adapter_files_digest
    from semantic import protocol

    output = Path(args.output_dir)
    resume_ckpt = Path(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    if resume_ckpt is not None:
        if not resume_ckpt.is_dir() or not (resume_ckpt / "adapter_model.safetensors").exists() or not (resume_ckpt / "training_manifest.json").exists():
            raise ValueError(f"Invalid resume checkpoint directory: {resume_ckpt}")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite an existing run")
    data_digest = sha(Path(args.data).read_bytes())
    if args.data_sha256 and data_digest != args.data_sha256:
        raise ValueError("Training file differs from the audited release")
    rows = read_training_rows(args.data, args.stage)
    if sha(Path(args.data).read_bytes()) != data_digest:
        raise ValueError("Training file changed during admission")
    ontology_sha = sha(Path(__file__).parents[1].joinpath("kg_agent/ontology.json").read_bytes())
    resume_manifest = None
    if resume_ckpt is not None:
        resume_manifest = json.loads((resume_ckpt / "training_manifest.json").read_text(encoding="utf-8"))
        if (
            not resume_manifest.get("completed")
            or resume_manifest.get("stage") != args.stage
            or resume_manifest.get("data_sha256") != data_digest
            or resume_manifest.get("ontology_sha256") != ontology_sha
            or resume_manifest.get("base_model") != args.base_model
        ):
            raise ValueError(f"Resume checkpoint manifest mismatch for {resume_ckpt}")
        prior_exp = resume_manifest.get("observed_exposure") or {}
        if (
            prior_exp.get("rows") != len(rows)
            or prior_exp.get("unique_rows_seen") != len(rows)
            or prior_exp.get("min_visits") != prior_exp.get("max_visits")
            or int(prior_exp.get("min_visits", 0)) < 1
        ):
            raise ValueError(f"Resume checkpoint must be a verified complete-epoch checkpoint: {resume_ckpt}")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    base_cfg = AutoConfig.from_pretrained(args.base_model, local_files_only=True)
    model_type = getattr(base_cfg, "model_type", "")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    encoded = [encode_row(row, tokenizer, args.max_length, skip_validate=True) for row in rows]
    lengths = [len(item["input_ids"]) for item in encoded]
    target_counts = [item["_choice_counts"]["completion_tokens"] for item in encoded]
    for index, item in enumerate(encoded):
        item.pop("_choice_counts")
        item["_row_index"] = index

    class Dataset:
        def __len__(self):
            return len(encoded)

        def __getitem__(self, index):
            return encoded[index]

    collator = CausalCollator(tokenizer)

    def tracked_collator(items):
        batch = collator(items)
        batch["_row_indices"] = [item["_row_index"] for item in items]
        return batch

    if args.liger_kernel:
        if model_type in ("qwen3_5", "qwen3_5_text"):
            from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3_5
            apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=True, cross_entropy=False)
        else:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen3
            apply_liger_kernel_to_qwen3(fused_linear_cross_entropy=True, cross_entropy=False)
    load_options = {}
    if args.quantization_bit == 4:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        load_options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map={"": 0}, **load_options)
    if args.quantization_bit == 4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    if model_type in ("qwen3_5", "qwen3_5_text"):
        # Adapt both full-attention layers (q/k/v/o_proj), Gated DeltaNet layers (in_proj_qkv/in_proj_z/out_proj), and MLP.
        lora_targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    else:
        lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.dropout,
        target_modules=lora_targets,
        task_type="CAUSAL_LM", bias="none"))
    model.enable_input_require_grads()
    initial = adapter_fingerprint(model, "default")
    counts = Counter()
    observed = {"successful_microsteps": 0, "supervised_tokens": 0}
    if resume_manifest is not None:
        prior_exp = resume_manifest["observed_exposure"]
        prior_visits = int(prior_exp["min_visits"])
        counts.update({i: prior_visits for i in range(len(rows))})
        observed["successful_microsteps"] = int(prior_exp["successful_microsteps"])
        observed["supervised_tokens"] = int(prior_exp["supervised_tokens"])
    started = time.time()
    receipt = {"contract": CONTRACT, "schema_version": ONTOLOGY["version"],
               "ontology_sha256": ontology_sha,
               "schema_source_sha256": ONTOLOGY["source_sha256"], "stage": args.stage, "variant": rows[0]["variant"],
               "base_model": args.base_model, "base_input_sha256": base_input_digest(args.base_model),
               "base_input_hash_scope": "config_and_tokenizer_not_base_weights",
               "data_sha256": data_digest,
               "audited_release_sha256_checked": bool(args.data_sha256),
               "protocol_sha256": sha(Path(protocol.__file__).read_bytes()),
               "trainer_sha256": sha(Path(__file__).read_bytes()),
               "parameters": vars(args), "completed": False, "smoke_only": args.smoke_only,
               "started_unix": started, "adapter_initial_sha256": initial,
               "resumed_from_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
               "resumed_from_step": resume_manifest["global_step"] if resume_manifest is not None else 0,
               "prior_elapsed_seconds": resume_manifest["elapsed_seconds"] if resume_manifest is not None else 0.0,
               "dataset": {"rows": len(rows), "empty_rows": sum(r["target_count"] == 0 for r in rows),
                           "source_groups": len({r["group_id"] for r in rows}),
                           "source_records": len({r["metadata"]["source_record_sha256"] for r in rows}),
                           "tokens_one_pass": sum(lengths), "max_tokens": max(lengths),
                           "target_tokens_one_pass": sum(target_counts), "max_target_tokens": max(target_counts),
                           "no_truncation": True, "prompt_loss_masked": True, "eos_supervised": True},
               "environment": {package: importlib.metadata.version(package) for package in ("torch", "transformers", "peft", "safetensors")},
               "selection_policy": "fixed epochs; compare checkpoints by complete frozen tune evaluation"}
    write_json(output / "training_manifest.json", receipt)

    class ObservedTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            indices = inputs.pop("_row_indices")
            supervised_tokens = int((inputs["labels"][:, 1:] != -100).sum().item())
            loss = super().training_step(model, inputs, num_items_in_batch)
            if not torch.isfinite(loss).all():
                raise RuntimeError("Non-finite training loss")
            counts.update(indices)
            observed["successful_microsteps"] += 1
            observed["supervised_tokens"] += supervised_tokens
            return loss

    class ReceiptCallback(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm", "learning_rate"):
                if name in (logs or {}) and not math.isfinite(float(logs[name])):
                    raise RuntimeError("Non-finite training statistic: " + name)
            progress = {"global_step": state.global_step, "epoch": state.epoch,
                        "elapsed_seconds": time.time() - started, "logs": logs or {},
                        "observed_exposure": {**exposure_summary(rows, counts), **observed}}
            write_json(output / "progress.json", progress)

        def on_save(self, args_, state, control, **kwargs):
            ckpt = output / f"checkpoint-{state.global_step}"
            if not ckpt.is_dir() or not (ckpt / "adapter_model.safetensors").exists():
                return
            ckpt_fp = adapter_fingerprint(model, "default")
            ckpt_receipt = {**receipt, "completed": True, "checkpoint_step": state.global_step,
                            "checkpoint_epoch": state.epoch, "finished_unix": time.time(),
                            "elapsed_seconds": time.time() - started,
                            "observed_exposure": {**exposure_summary(rows, counts), **observed},
                            "adapter_final_sha256": ckpt_fp,
                            "adapter_files_sha256": adapter_files_digest(ckpt),
                            "global_step": state.global_step}
            write_json(ckpt / "training_manifest.json", ckpt_receipt)

    import inspect
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs = dict(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation, bf16=True, tf32=True,
        optim="adamw_torch", lr_scheduler_type="cosine",
        weight_decay=args.weight_decay, max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        logging_first_step=True, logging_nan_inf_filter=False, report_to=[],
        save_strategy="epoch", save_total_limit=4, save_only_model=False,
        dataloader_num_workers=0, dataloader_drop_last=False, remove_unused_columns=False,
        seed=args.seed, data_seed=args.seed, disable_tqdm=True,
    )
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        ta_kwargs["warmup_steps"] = args.warmup_ratio
    if "activation_checkpointing" in ta_params:
        ta_kwargs["activation_checkpointing"] = True
        ta_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        ta_kwargs["gradient_checkpointing"] = True
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "group_by_length" in ta_params:
        ta_kwargs["group_by_length"] = args.group_by_length
    elif args.group_by_length:
        raise ValueError("group_by_length is not supported in this transformers version")
    training_args = TrainingArguments(**ta_kwargs)
    trainer = ObservedTrainer(model=model, args=training_args, train_dataset=Dataset(),
                              data_collator=tracked_collator, callbacks=[ReceiptCallback()])
    try:
        result = trainer.train(resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None)
        final = adapter_fingerprint(model, "default")
        if final == initial:
            raise RuntimeError("Adapter weights did not change")
        if resume_manifest is not None and final == resume_manifest.get("adapter_final_sha256"):
            raise RuntimeError("Resumed adapter weights did not change after checkpoint")
        if not all(torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad):
            raise RuntimeError("Non-finite saved adapter parameter")
        exposure = exposure_summary(rows, counts)
        if not args.smoke_only and exposure["min_visits"] < int(args.epochs):
            raise RuntimeError("Formal run did not process every row for every epoch")
        model.save_pretrained(output, safe_serialization=True)
        tokenizer.save_pretrained(output)
        disk = load_file(str(output / "adapter_model.safetensors"), device="cpu")
        live = get_peft_model_state_dict(model)
        if disk.keys() != live.keys() or any(not torch.equal(disk[k], live[k].detach().cpu()) for k in disk):
            raise RuntimeError("Saved adapter weights differ from trained tensors")
        receipt.update({"completed": True, "finished_unix": time.time(),
                        "elapsed_seconds": time.time() - started, "observed_exposure": {**exposure, **observed},
                        "adapter_final_sha256": final, "adapter_files_sha256": adapter_files_digest(output),
                        "saved_weights_bitwise_verified": True, "metrics": result.metrics,
                        "global_step": trainer.state.global_step})
        trainer.save_state()
        write_json(output / "training_manifest.json", receipt)
        print(canonical({"completed": True, "output_dir": str(output), "stage": args.stage,
                         "exposure": exposure, "elapsed_seconds": receipt["elapsed_seconds"]}), flush=True)
    except BaseException as exc:
        receipt.update({"completed": False, "failed": True, "exception_type": type(exc).__name__,
                        "elapsed_seconds": time.time() - started,
                        "observed_exposure": {**exposure_summary(rows, counts), **observed}})
        write_json(output / "training_manifest.json", receipt)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--liger-kernel", action="store_true")
    parser.add_argument("--quantization-bit", type=int, choices=[0, 4], default=4)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data-sha256", help="Expected SHA256 from the audited release manifest")
    parser.add_argument("--stage", choices=["entities", "relations"], required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--warmup-ratio", type=float, default=.05)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=False)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
