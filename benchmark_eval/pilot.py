"""Prepare the fixed development-only SLM, Qwen 3.8 and Qwen 4 pilot. No inference."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from slm.breadth import EVALUATION_SOURCE_FAMILY

from .prepare import ROOT, prepare
from .settings import Settings
from .storage import sha, write
from .tasks import load_tasks

DEV = ROOT / 'data/v7-benchmarks47-fresh-2026-09-16/dev-suite.json'
DEV_SHA256 = 'd0bee631eff9497e0492294099710c215d37963656bcc25d5317d88a809c3a62'
MODEL = ROOT / 'runs/fresh47-97m-2026-09-16/model'
PROFILES = ('slm97m', 'qwen38', 'qwen4')
SEED = 'development-pilot-20261228'


def rank(*parts):
    return hashlib.sha256(json.dumps([SEED, *parts]).encode()).digest()


def select(tasks, families=EVALUATION_SOURCE_FAMILY):
    """Cover each source once, with a second item for single-source families."""
    by_source = defaultdict(list)
    for task in tasks:
        by_source[task['source']].append(task)
    by_family = defaultdict(list)
    for source in by_source:
        by_family[families[source]].append(source)
    queues = {}
    for family, sources in by_family.items():
        queue = []
        for source in sorted(sources, key=lambda s: rank('source', s)):
            rows = sorted(by_source[source], key=lambda t: rank('task', source, t['id']))
            count = 2 if len(sources) == 1 else 1
            if len(rows) < count:
                raise ValueError(f'Insufficient development tasks for {source}')
            queue.extend(rows[:count])
        queues[family] = queue
    # Interleave families so even an interrupted run reaches a diverse prefix.
    order = sorted(queues, key=lambda f: rank('family', f))
    return [queues[f][i] for i in range(max(map(len, queues.values()))) for f in order if i < len(queues[f])]


def prepare_pilot(metadata_dir, output):
    if sha(DEV) != DEV_SHA256:
        raise ValueError('Expected the frozen Fresh47 development suite')
    tasks = select(load_tasks(DEV))
    sources = {t['source'] for t in tasks}
    families = Counter(EVALUATION_SOURCE_FAMILY[t['source']] for t in tasks)
    if sources != set(EVALUATION_SOURCE_FAMILY) - {'hotpotqa'} or len(families) != 13:
        raise ValueError('Development source coverage changed')
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    suite = output / 'pilot.json'
    write(suite, tasks)
    plans = {}
    for name in PROFILES:
        config = Settings.load(ROOT / 'benchmark_eval/profiles' / f'{name}.json').to_dict()
        if name == 'slm97m':
            options = dict(model_dir=MODEL, checkpoint=MODEL / 'checkpoint-0215720/model.safetensors')
        else:
            config.update(context_tokens=16384)
            options = dict(metadata=metadata_dir / f'{name}-metadata.json')
        config.update(max_output_tokens=1024, task_seconds=240)
        profile = output / f'{name}.json'
        write(profile, config)
        plans[name] = prepare(profile, suite, output / name, **options)
        if plans[name]['rejected']:
            raise ValueError(f'Pilot includes unsupported contexts for {name}')
    index = dict(
        seed=SEED,
        development_sha256=DEV_SHA256,
        suite_sha256=sha(suite),
        sources=len(sources),
        tasks=len(tasks),
        families=dict(families),
        plans=plans,
    )
    write(output / 'index.json', index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_pilot(args.metadata_dir, args.output), indent=2))


if __name__ == '__main__':
    main()
