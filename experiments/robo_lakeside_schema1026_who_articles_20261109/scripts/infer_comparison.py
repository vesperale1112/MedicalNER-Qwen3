"""Offline, matched Qwen3 inference; one independent worker per GPU/model."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from build_combined import sha256_file, write_json

RUN = Path(__file__).resolve().parents[1]


def main(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments

    directory = RUN / "comparison"
    contract = json.loads((directory / "EVALUATION_CONTRACT.json").read_text())
    assert sha256_file(directory / "cases.json") == contract["cases_sha256"]
    cases = json.loads((directory / "cases.json").read_text())
    training = json.loads((RUN / "TRAINING_CONTRACT.json").read_text())
    settings = contract["generation"]
    output = directory / (args.label + ".predictions.jsonl")
    completed = {}
    if output.exists():
        for line in output.read_text().splitlines():
            record = json.loads(line)
            assert record["cases_sha256"] == contract["cases_sha256"]
            completed[record["case_id"]] = record
    expected_ids = {case["case_id"] for case in cases}
    assert set(completed) <= expected_ids
    if set(completed) == expected_ids:
        print("ALREADY_COMPLETE", args.label, flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(training["model"], local_files_only=True, trust_remote_code=False)
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="qwen3", enable_thinking=False))
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(training["model"], local_files_only=True, trust_remote_code=False,
                                               dtype=torch.bfloat16, quantization_config=quantization,
                                               device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    provenance = {"label": args.label, "adapter": str(args.adapter), "weights_sha256": sha256_file(args.adapter / "adapter_model.safetensors"),
                  "adapter_config_sha256": sha256_file(args.adapter / "adapter_config.json"), "cases_sha256": contract["cases_sha256"],
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": torch.cuda.get_device_name(0),
                  "base_model": training["model"], "settings": settings, "load_seconds": time.time() - started}
    write_json(directory / (args.label + ".provenance.json"), provenance)

    class OutputBlockDone(StoppingCriteria):
        def __init__(self, prompt_width):
            self.prompt_width = prompt_width
            self.finish_lengths = {}

        def __call__(self, input_ids, scores, **kwargs):
            tails = tokenizer.batch_decode(input_ids[:, max(self.prompt_width, input_ids.shape[1] - 32):], skip_special_tokens=False)
            done = []
            for index, tail in enumerate(tails):
                finished = "</output>" in tail
                if finished and index not in self.finish_lengths:
                    self.finish_lengths[index] = input_ids.shape[1] - self.prompt_width
                done.append(finished)
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    remaining = [case for case in cases if case["case_id"] not in completed]
    with output.open("a", buffering=1) as stream:
        for offset in range(0, len(remaining), settings["batch_size"]):
            batch = remaining[offset:offset + settings["batch_size"]]
            prompts = [template.encode_oneturn(tokenizer, case["row"]["messages"][1:], system=case["row"]["messages"][0]["content"])[0] for case in batch]
            assert all(len(prompt) == case["metadata"]["prompt_tokens"] for prompt, case in zip(prompts, batch))
            width = max(map(len, prompts))
            input_ids = torch.tensor([[pad_id] * (width - len(prompt)) + prompt for prompt in prompts], device="cuda")
            mask = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts], device="cuda")
            stopper = OutputBlockDone(width)
            tick = time.time()
            with torch.inference_mode():
                result = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=settings["max_new_tokens"],
                                        max_time=settings["max_batch_seconds"], do_sample=False, num_beams=1, use_cache=True,
                                        pad_token_id=pad_id, eos_token_id=eos, stopping_criteria=StoppingCriteriaList([stopper]),
                                        return_dict_in_generate=True, output_scores=False)
            torch.cuda.synchronize()
            elapsed = time.time() - tick
            generated = result.sequences[:, width:].tolist()
            for index, (case, token_ids) in enumerate(zip(batch, generated)):
                finish = stopper.finish_lengths.get(index)
                reason = "output_end" if finish is not None else "token_limit"
                if finish is not None:
                    token_ids = token_ids[:finish]
                else:
                    stops = [i for i, value in enumerate(token_ids) if value in eos_ids]
                    if stops:
                        token_ids, reason = token_ids[:stops[0]], "eos"
                    elif elapsed >= settings["max_batch_seconds"]:
                        reason = "batch_time_limit"
                record = {"case_id": case["case_id"], "source_type": case["metadata"]["source_type"], "label": args.label,
                          "response": tokenizer.decode(token_ids, skip_special_tokens=False), "generated_tokens": len(token_ids),
                          "prompt_tokens": len(prompts[index]), "batch_seconds": elapsed, "stop_reason": reason,
                          "cases_sha256": contract["cases_sha256"], "adapter_sha256": provenance["weights_sha256"]}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(json.dumps({"label": args.label, "completed": len(completed) + offset + len(batch), "total": len(cases), "batch_seconds": round(elapsed, 2)}, ensure_ascii=False), flush=True)
            del result, input_ids, mask
    write_json(directory / (args.label + ".complete.json"), {**provenance, "completed": len(cases), "total_seconds_including_load": time.time() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=["previous_sft750", "new_halfway"])
    parser.add_argument("--adapter", required=True, type=Path)
    main(parser.parse_args())
