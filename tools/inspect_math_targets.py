"""Count candidate short targets in verified training files. No output text or weight access."""

import json
import re
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from benchmark_eval.pilot import DEV, MODEL
from benchmark_eval.storage import sha
from benchmark_eval.tasks import number
from prompt_study.policy import options, reference, render

PLAN_HASH = '6b963b91190e9c7b691b60304d5994b46d5465f27c2c4e00c49ab1e4139c8740'


def target(task):
    answer = task['reference'].strip()
    if task['source'] == 'gsm8k':
        if answer.count('####') == 1:
            value = answer.split('####')[1].strip()
            if number(value) is not None:
                return value
    elif task['source'] == 'aqua_rat':
        if answer.count('Answer:') == 1:
            try:
                index = reference(task)
                lines = task['prompt'].rstrip().splitlines()[-len(options(task)) :]
                return lines[index][2:].strip()
            except ValueError:
                return None
    elif task['source'] == 'math':
        # Exclude multiple boxes and nested LaTeX. This is a feasibility lower bound.
        match = re.search(r'\\boxed\{([^{}\n]+)\}', answer)
        if match and answer.count('\\boxed{') == 1:
            return match[1].strip()
    elif task['source'] == 'tabmwp' and '\n' not in answer:
        return answer
    return None


def inspect():
    plan = MODEL.parent / 'plan.json'
    if sha(plan) != PLAN_HASH:
        raise ValueError('Training plan changed')
    inputs = json.loads(plan.read_bytes())['inputs']

    def verified(name):
        path = DEV.parent / name
        if sha(path) != inputs[str(path)]:
            raise ValueError('Training input mismatch')
        return path

    tok = Tokenizer.from_file(str(verified('tokenizer.json')))
    result = {}
    for source in ('math', 'gsm8k', 'aqua_rat', 'tabmwp'):
        tokens = np.memmap(verified(source + '.train.bin'), dtype=np.uint16, mode='r')
        index = np.load(verified(source + '.train.index.npy'), allow_pickle=False)
        stats = Counter(
            records=len(index), unresolved=0, over_context=0, over_64=0, eligible=0, original_over_256=0
        )
        for offset, length in index:
            ids = tokens[offset : offset + length].tolist()
            boundary = ids.index(tok.token_to_id('<answer>'))
            if ids[-2] != tok.token_to_id('<eos>'):
                raise ValueError('Missing EOS')
            answer = tok.decode(ids[boundary + 1 : -2]).strip()
            prompt = tok.decode(ids[2:boundary]).strip()
            task = dict(source=source, prompt=prompt, reference=answer, legacy={})
            stats['original_over_256'] += int(len(tok.encode(answer).ids) > 256)
            short = target(task)
            if not short:
                stats['unresolved'] += 1
                continue
            if len(tok.encode(short).ids) > 64:
                stats['over_64'] += 1
                continue
            formatted = '<bos><question>\n' + render(task, 'revised') + '\n<answer>\n' + short + '<eos>\n'
            stats['over_context' if len(tok.encode(formatted).ids) > 1024 else 'eligible'] += 1
        result[source] = stats
    return dict(training_plan_sha256=PLAN_HASH, by_source=result)


if __name__ == '__main__':
    print(json.dumps(inspect(), indent=2, sort_keys=True))
