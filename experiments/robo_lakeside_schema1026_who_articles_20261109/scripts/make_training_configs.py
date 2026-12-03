"""Write reproducible QLoRA configs for the verified remote 8K balanced data."""
import hashlib
import json
from pathlib import Path

import yaml

RUN = Path(__file__).resolve().parents[1]
QWEN = Path('/home/lakeside/Documents/Qwen')
REMOTE_RUN = QWEN / 'MedicalNER-Qwen3/experiments' / RUN.name
OUTPUT = QWEN / 'outputs' / RUN.name


def main():
    report = json.loads((RUN / 'data/balanced_training_manifest.json').read_text())
    assert report['counts']['train']['who'] == report['counts']['train']['articles']
    assert report['cutoff_len'] == 8192 and report['supervised_json_targets_truncated'] == 0
    digest = report['train_balanced_sha256'][:12]
    base = {
        'model_name_or_path': str(QWEN / 'models/Qwen3-8B'),
        'trust_remote_code': False,
        'stage': 'sft', 'do_train': True, 'finetuning_type': 'lora',
        'lora_rank': 8, 'lora_alpha': 16, 'lora_dropout': .05, 'lora_target': 'all',
        'quantization_bit': 4, 'quantization_type': 'nf4', 'double_quantization': True,
        'dataset_dir': str(REMOTE_RUN / 'data'),
        'dataset': 'medicalner_balanced_schema1026_train',
        'eval_dataset': 'medicalner_balanced_schema1026_dev',
        'template': 'qwen3', 'enable_thinking': False, 'train_on_prompt': False,
        'cutoff_len': 8192, 'packing': False, 'val_size': 0,
        'preprocessing_num_workers': 8, 'dataloader_num_workers': 2,
        'tokenized_path': str(QWEN / '.cache/medicalner' / RUN.name / ('balanced_8k_' + digest)),
        'output_dir': str(OUTPUT / 'qlora_balanced_8k'),
        'overwrite_output_dir': False,
        'logging_steps': 1, 'logging_first_step': True, 'save_strategy': 'steps',
        'save_steps': 50, 'save_total_limit': 3, 'plot_loss': True, 'report_to': 'none',
        'load_best_model_at_end': True, 'metric_for_best_model': 'eval_loss', 'greater_is_better': False,
        'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 8,
        'learning_rate': 5e-5, 'num_train_epochs': 3.0, 'lr_scheduler_type': 'cosine',
        'warmup_ratio': .05, 'weight_decay': .01, 'max_grad_norm': 1.0,
        'optim': 'adamw_torch', 'bf16': True, 'flash_attn': 'sdpa',
        'enable_liger_kernel': True, 'gradient_checkpointing': True, 'use_reentrant_gc': False,
        'per_device_eval_batch_size': 1, 'eval_strategy': 'steps', 'eval_steps': 50,
        'ddp_timeout': 1800, 'ddp_find_unused_parameters': False,
        'seed': 42, 'data_seed': 42, 'include_num_input_tokens_seen': True,
    }
    smoke = dict(base)
    smoke.update(dataset='medicalner_schema1026_longest_smoke', eval_dataset=None,
                 max_steps=2, num_train_epochs=1.0, gradient_accumulation_steps=1,
                 preprocessing_num_workers=1, dataloader_num_workers=0,
                 tokenized_path=str(QWEN / '.cache/medicalner' / RUN.name / 'smoke_longest_8k'),
                 output_dir=str(OUTPUT / 'smoke_longest_8k'), overwrite_output_dir=True,
                 eval_strategy='no', save_strategy='no', load_best_model_at_end=False,
                 plot_loss=False, warmup_ratio=0.0)
    smoke.pop('eval_dataset')
    directory = RUN / 'configs'
    directory.mkdir(exist_ok=True)
    for name, config in [('train_balanced_8k.yaml', base), ('smoke_longest_8k.yaml', smoke)]:
        (directory / name).write_text(yaml.safe_dump(config, sort_keys=False))
    contract = {'host': 'robo-lakeside', 'remote_run': str(REMOTE_RUN), 'environment': str(QWEN / '.venv'),
                'model': str(QWEN / 'models/Qwen3-8B'), 'outputs': str(OUTPUT),
                'train_file': 'data/train_balanced_8k.json', 'train_sha256': report['train_balanced_sha256'],
                'dev_file': 'data/dev_balanced_8k.json', 'dev_sha256': report['dev_balanced_sha256'],
                'smoke_file': 'data/smoke_longest_8k.json',
                'smoke_sha256': hashlib.sha256((RUN / 'data/smoke_longest_8k.json').read_bytes()).hexdigest(),
                'train_counts': report['counts']['train'], 'dev_counts': report['counts']['dev'],
                'schema': 'medical-kg-extraction-v3.2.0', 'cutoff_len': 8192,
                'epochs': 3, 'effective_global_batch': 16, 'cuda_visible_devices': '0,1',
                'config_sha256': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in ['train_balanced_8k.yaml', 'smoke_longest_8k.yaml']}}
    (RUN / 'TRAINING_CONTRACT.json').write_text(json.dumps(contract, indent=2) + '\n')
    print(json.dumps(contract, indent=2))


if __name__ == '__main__':
    main()
