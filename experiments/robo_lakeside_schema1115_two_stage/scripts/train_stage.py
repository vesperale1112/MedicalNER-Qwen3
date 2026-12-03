"""Launch one schema1115 adapter from the audited two-stage release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


RELEASE = Path(__file__).resolve().parents[1]
AGENT = RELEASE / "implementation/agent"
WORKSPACE = RELEASE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("entities", "relations"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--long-tail", action="store_true", help="Train from the balanced schema1115 supplement")
    args = parser.parse_args()
    release_dir = RELEASE / "long_tail/balanced" if args.long_tail else RELEASE
    manifest = json.loads((release_dir / "STAGE_RELEASE.json").read_text(encoding="utf-8"))
    ontology = AGENT / "kg_agent/ontology.json"
    if (not manifest["token_length_audit_passed"] or manifest["targets_truncated"]
            or hashlib.sha256(ontology.read_bytes()).hexdigest() != manifest["ontology_sha256"]):
        raise ValueError("Invalid ontology or token audit for training release")
    item = manifest["stages"][args.stage]
    source = release_dir / item["smoke_file" if args.smoke else "file"]
    output_name = f"smoke_{args.stage}" if args.smoke else args.stage
    run_name = RELEASE.name + "_long_tail" if args.long_tail else RELEASE.name
    output = WORKSPACE / "outputs" / run_name / output_name
    command = [sys.executable, str(AGENT / "semantic/train.py"), "--stage", args.stage,
               "--data", str(source), "--data-sha256", item["smoke_sha256" if args.smoke else "sha256"],
               "--base-model", str(WORKSPACE / "models/Qwen3-8B"), "--output-dir", str(output),
               "--epochs", "3", "--learning-rate", "0.00005", "--batch-size", "1",
               "--gradient-accumulation", "1" if args.smoke else "16", "--dropout", "0.05",
               "--max-length", str(manifest["cutoff_len"]), "--logging-steps", "1", "--liger-kernel"]
    if args.smoke:
        command.extend(("--smoke-only", "--max-steps", "2"))
    environment = dict(os.environ, PYTHONPATH=str(AGENT), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    os.execve(sys.executable, command, environment)


if __name__ == "__main__":
    main()
