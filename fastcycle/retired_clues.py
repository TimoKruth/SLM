"""Protect all candidates and controls from the natural-clue study, using question text alone."""

import hashlib
import json

from benchmark_eval.prepare import ROOT
from benchmark_eval.tasks import normalized
from screening.prepare import need

from . import retired_panels, retired_practice
from .learning_data import FACT_HEADER
from .replication_panel import body_key

REQUESTS = ROOT / 'runs/clues-2027-01-01/retire.json'
RECEIPT = ROOT / 'reports/clues-2027-01-01/preparation.json'


def extend(retired, entries, expected):
    groups, prompts, bodies = map(set, retired)
    questions = []
    for group, prompt in entries:
        need(group not in groups and normalized(prompt) not in prompts, 'Duplicate or spent request')
        groups.add(group)
        prompts.add(normalized(prompt))
        if body := body_key(prompt):
            need(body not in bodies, 'Repeated passage')
            bodies.add(body)
        else:
            need(prompt.startswith(FACT_HEADER), 'Unexpected question format')
            questions.append((group, [prompt.removeprefix(FACT_HEADER)]))
    need(len(entries) == expected and questions, 'Missing requests')
    return (groups, prompts, bodies), questions


def exclusions():
    """Pass the first result to the internal filter and the second to blocked_groups."""
    receipt = json.loads(RECEIPT.read_bytes())
    need(REQUESTS.resolve() == REQUESTS, 'Linked inventory')
    raw = REQUESTS.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == receipt['retire_sha256'], 'Changed question inventory')
    retired, new = extend(retired_panels.exclusions(), json.loads(raw), receipt['coverage']['retired'])
    practice = retired_practice.Exclusions([*retired_practice._read(ROOT), *new])
    return retired, practice


if __name__ == '__main__':
    (groups, prompts, bodies), practice = exclusions()
    print(
        f'Protected {len(groups)} groups, {len(prompts)} prompts, {len(bodies)} passages and {len(practice.groups)} practice groups'
    )
