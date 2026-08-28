import json
import random

data = [json.loads(l) for l in open('/root/autodl-tmp/LLM/MSC_project_fin/data/train_label.jsonl')]

random.seed(42)

for diff in ['simple', 'chain', 'abstractive']:
    samples = [d for d in data if d['difficulty'] == diff]
    picked  = random.sample(samples, min(10, len(samples)))
    print(f'\n===== {diff} ({len(samples)} 条) =====')
    for i, d in enumerate(picked):
        print(f'[{i+1}]')
        print(f'text    : {d["text"][:150]}')
        print(f'question: {d["question"]}')
        print(f'answer  : {d["answer"]}')
        print(f'label   : {d["difficulty"]}')
        print()