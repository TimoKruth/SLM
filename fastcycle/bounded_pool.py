"""Fresh47 sampling for new studies. Historical samplers stay byte-identical."""

import json
import random
from collections import Counter, defaultdict

from benchmark_eval.tasks import normalized
from screening.prepare import DATA, need

from .adapter_panel import SPLITS
from .long_data import ROUTES
from .replication_panel import body_key

CAP = 3500
SEED = 30124000


def offer(pool, item, seen, cap, rng):
    """Algorithm R, with a one-based count of observations including this item."""
    need(cap > 0 and seen > 0 and len(pool) == min(seen - 1, cap), 'Reservoir state drift')
    if seen <= cap:
        pool.append(item)
    else:
        index = rng.randrange(seen)
        if index < cap:
            pool[index] = item


def reservoir(summary):
    held, prompts, bodies = set(), set(), set()
    scanned, seen = Counter(), Counter()
    pools = defaultdict(list)
    rng = random.Random(SEED)
    sources = set().union(*ROUTES.values())
    for name in ('confirmation.jsonl', 'records.jsonl'):
        with (DATA / name).open() as stream:
            for line in stream:
                row = json.loads(line)
                source = row['source']
                scanned[row['split']] += 1
                if row['split'] != 'train':
                    held.add(row['group'])
                    prompts.add(normalized(row['prompt']))
                    if b := body_key(row['prompt']):
                        bodies.add(b)
                elif source in sources:
                    need(name == 'records.jsonl' and row['original_split'] == 'train', 'Invalid provenance')
                    seen[source] += 1
                    offer(pools[source], row, seen[source], CAP, rng)
    need(scanned == SPLITS and set(pools) == sources, 'Invalid training inventory')
    for src in sorted(pools):
        rows = pools.pop(src)
        need(len(rows) == min(seen[src], CAP), 'Source cap violation')
        summary[src] = dict(available=seen[src], sampled=len(rows), retained=0)
        for row in rows:
            p = row['prompt']
            if row['group'] in held or normalized(p) in prompts or body_key(p) in bodies:
                continue
            summary[src]['retained'] += 1
            yield src, p, row['answer'], row['group']
