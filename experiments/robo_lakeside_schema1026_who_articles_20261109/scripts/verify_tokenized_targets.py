"""Check that cached SFT labels still contain every complete graph JSON target."""
import argparse
import collections
import json
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from build_combined import fingerprint, parse_target, write_json


def main(args):
    run = Path(__file__).resolve().parents[1]
    contract = json.loads((run / 'TRAINING_CONTRACT.json').read_text())
    expected_rows = json.loads((run / contract[args.kind + '_file']).read_text())
    expected = collections.Counter(fingerprint(parse_target(row)) for row in expected_rows)
    cached = load_from_disk(str(args.cache))
    dataset = cached['train'] if hasattr(cached, 'keys') and 'train' in cached else cached
    tokenizer = AutoTokenizer.from_pretrained(contract['model'], local_files_only=True, trust_remote_code=False)
    actual = collections.Counter()
    maximum = 0
    for row in dataset:
        maximum = max(maximum, len(row['input_ids']))
        assert len(row['input_ids']) <= contract['cutoff_len']
        label_ids = [token for token in row['labels'] if token != -100]
        text = tokenizer.decode(label_ids, skip_special_tokens=False)
        assert text.lstrip().startswith('<output>') and '</output>' in text, 'incomplete graph target'
        assert '<think>' not in text, 'reasoning accidentally became a supervised target'
        body = text.split('<output>', 1)[1].split('</output>', 1)[0]
        actual[fingerprint(json.loads(body))] += 1
    assert actual == expected, 'preprocessing lost or changed graph targets'
    report = dict(kind=args.kind, samples=len(dataset), max_input_tokens=maximum,
                  all_cached_graph_targets_match_frozen_data=True, truncated_json_targets=0)
    write_json(run / 'reports' / (args.kind + '_tokenized_targets.json'), report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['smoke', 'train'], required=True)
    parser.add_argument('--cache', type=Path, required=True)
    main(parser.parse_args())
