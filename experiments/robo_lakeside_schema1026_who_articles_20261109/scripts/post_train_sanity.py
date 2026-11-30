"""Load the trained adapter and check two held-out outputs against schema1026."""
import json
import os
from pathlib import Path

from build_combined import graph_errors, write_json
from llamafactory.chat import ChatModel


def main():
    run = Path(__file__).resolve().parents[1]
    contract = json.loads((run / 'TRAINING_CONTRACT.json').read_text())
    output = Path(contract['outputs']) / 'qlora_balanced_8k'
    chat = ChatModel({'model_name_or_path': contract['model'], 'adapter_name_or_path': str(output),
                      'template': 'qwen3', 'enable_thinking': False, 'infer_dtype': 'bfloat16',
                      'quantization_bit': 4, 'quantization_type': 'nf4', 'double_quantization': True,
                      'trust_remote_code': False, 'flash_attn': 'sdpa', 'max_new_tokens': 8192})
    results = []
    for origin, filename in [('who', 'dev_who_8k.json'), ('articles', 'dev_articles_selected_8k.json')]:
        rows = json.loads((run / 'data' / filename).read_text())
        row = min(rows, key=lambda r: len(r['messages'][1]['content']))
        messages = row['messages']
        answer = chat.chat(messages[1:2], system=messages[0]['content'], do_sample=False, max_new_tokens=8192)[0]
        text = answer.response_text
        record = dict(source_type=origin, response=text, response_tokens=answer.response_length,
                      evaluation_scope='two held-out format/source/schema sanity examples, not clinical gold or an F1 benchmark')
        try:
            assert text.strip().startswith('<output>') and text.strip().endswith('</output>')
            graph = json.loads(text.split('<output>', 1)[1].split('</output>', 1)[0])
            user = messages[1]['content']
            if origin == 'who':
                head, source = user.split('\n\nSource text:\n', 1)
                canonical = json.loads(head.split('Canonical WHO metadata:\n', 1)[1])
                context = dict(source_context=source, source_title=canonical['title'], source_code=canonical['ICD-11 Code'])
            else:
                head, source = user.split('\n\nAbstract:\n', 1)
                canonical = json.loads(head.split('Bibliographic metadata:\n', 1)[1])
                context = dict(source_context=source, metadata_context='\n'.join((canonical['title'], canonical['DOI'])))
            record['schema_source_errors'] = graph_errors(graph, context)
        except Exception as error:
            record['schema_source_errors'] = [str(error) or type(error).__name__]
        record['passed'] = not record['schema_source_errors']
        results.append(record)
    write_json(run / 'reports/post_train_sanity.json', {'examples': results, 'passed_examples': sum(r['passed'] for r in results), 'external_api_requests': 0})
    print('POST_TRAIN_SANITY_RECORDED', sum(r['passed'] for r in results), '/', len(results), flush=True)
    if not all(record['passed'] for record in results):
        raise SystemExit(3)


if __name__ == '__main__':
    main()
