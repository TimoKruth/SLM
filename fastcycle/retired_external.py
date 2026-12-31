"""Exclude both private external comparisons using request text only."""

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need
from tools.screen_report import read

from . import learning_data
from .long_panel import grams
from .options import parse_options

REQUESTS = ROOT / 'runs/support-2026-12-31/requests.json'
DIGEST = '33329304fb52fb6d15bd0c58b014380a01f635a4f2a12bd02bea7cda89163fa3'


def extend(previous, prompts, expected):
    blocked = set(previous)
    stems = set()
    need(isinstance(prompts, list) and len(prompts) == expected, 'Wrong external inventory')
    for p in prompts:
        item = parse_options(p) if isinstance(p, str) else None
        need(item and len(item.texts) == 4, 'Invalid retired question')
        stem = item.stem.partition('Question: ')[2]
        tokens = set(grams(stem))
        need(
            tokens and normalized(stem) not in stems and blocked.isdisjoint(tokens), 'Repeated or short stem'
        )
        stems.add(normalized(stem))
        blocked.update(tokens)
    return blocked


def exclusions():
    need(sha(REQUESTS) == DIGEST, 'Changed support request file')
    return extend(learning_data.exclusions(), read(REQUESTS), 923)


if __name__ == '__main__':
    print(f'Checked 768 + 923 retired questions, excluding {len(exclusions())} distinct 12-word sequences.')
