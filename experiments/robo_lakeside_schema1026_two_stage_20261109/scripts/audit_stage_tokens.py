"""Use the real Qwen template to freeze complete, balanced semantic targets."""
from collections import Counter
import json
from pathlib import Path

from common import RUN, sha, write_json, write_jsonl
from build_stage_release import select
from generative.chat import render_prompt


def main():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('/home/lakeside/Documents/Qwen/models/Qwen3-8B', local_files_only=True)
    manifest = json.loads((RUN / 'STAGE_RELEASE.json').read_text())
    if manifest.get('token_length_audit_passed'):
        for item in manifest['stages'].values():
            assert sha((RUN / item['file']).read_bytes()) == item['sha256']
        print('ALREADY_AUDITED', flush=True)
        return
    excluded, lengths_all = [], []
    for stage, item in manifest['stages'].items():
        path = RUN / item['file']
        assert sha(path.read_bytes()) == item['sha256']
        path.with_name('pre_length_' + path.name).write_bytes(path.read_bytes())
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        eligible = {'who_icd11': [], 'research_article': []}
        lengths = {}
        for row in rows:
            prompt = tokenizer.encode(render_prompt(tokenizer, row['prompt']), add_special_tokens=False)
            target = tokenizer.encode(row['completion'], add_special_tokens=False) + [tokenizer.eos_token_id]
            info = {'id': row['id'], 'stage': stage, 'source_type': row['metadata']['source_type'], 'prompt_tokens': len(prompt), 'target_tokens': len(target), 'total_tokens': len(prompt) + len(target)}
            lengths_all.append(info);lengths[row['id']] = info
            if info['total_tokens'] > 8192:
                excluded.append(info)
            else:
                eligible[row['metadata']['source_type']].append(row)
        count = min(map(len, eligible.values()))
        selected = select(eligible['who_icd11'], count, 42) + select(eligible['research_article'], count, 43)
        import random
        random.Random(42).shuffle(selected)
        write_jsonl(path, selected)
        ordered = sorted(selected, key=lambda row: lengths[row['id']]['total_tokens'])
        smoke = [ordered[-1], ordered[len(ordered)//2]]
        assert smoke[0]['id'] != smoke[1]['id']
        smoke_path = RUN / 'data' / ('smoke_' + stage + '.jsonl')
        write_jsonl(smoke_path, smoke)
        item.update(pre_length_sha256=item['sha256'],sha256=sha(path.read_bytes()),rows=len(selected),who=count,articles=count,
                    max_tokens=max(lengths[row['id']]['total_tokens'] for row in selected),
                    tokens_one_pass=sum(lengths[row['id']]['total_tokens'] for row in selected),
                    max_target_tokens=max(lengths[row['id']]['target_tokens'] for row in selected),
                    smoke_file=str(smoke_path.relative_to(RUN)),smoke_sha256=sha(smoke_path.read_bytes()),
                    positive_annotation_records_per_pass=sum(row['target_count'] for row in selected))
        print('STAGE_AUDITED',stage,len(selected),'WHO/ARTICLE',count,count,'MAX_TOKENS',item['max_tokens'],flush=True)
    manifest.update(token_length_audit_passed=True,cutoff_len=8192,targets_truncated=0,overlength_rows_quarantined=len(excluded))
    write_json(RUN/'reports/token_lengths.json',lengths_all)
    write_json(RUN/'reports/overlength_quarantine.json',excluded)
    write_json(RUN/'STAGE_RELEASE.json',manifest)


if __name__ == '__main__':
    main()
