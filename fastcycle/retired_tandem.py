"""Protect tandem ranking groups and choice stems without opening any model outputs."""

import json

from benchmark_eval.storage import sha
from benchmark_eval.tasks import normalized
from screening.prepare import need

from . import retired_interleave, study_tandem, tandem_data
from .replication_panel import body_key


def extend(retired, entries, expected):
    groups, prompts, bodies = map(set, retired)
    stems = set()
    need(len(entries) == expected > 0, 'Incomplete tandem cohort')
    for group, prompt in entries:
        stem = tandem_data.identity(prompt)
        need(stem and group not in groups and normalized(prompt) not in prompts, 'Reused tandem request')
        groups.add(group)
        prompts.add(normalized(prompt))
        stems.add(stem)
        if body := body_key(prompt):
            bodies.add(body)
    return (groups, prompts, bodies), stems


def exclusions():
    retired, practice = retired_interleave.exclusions()
    receipt = json.loads((study_tandem.REPORT / 'preparation.json').read_bytes())
    path = study_tandem.RUN / 'retire.json'
    need(path.resolve() == path and sha(path) == receipt['retire_sha256'], 'Changed tandem inventory')
    panels, stems = extend(retired, json.loads(path.read_bytes()), receipt['coverage']['items'])
    return panels, practice, stems


if __name__ == '__main__':
    (groups, prompts, bodies), practice, stems = exclusions()
    print(
        f'Protected {len(groups)} groups, {len(prompts)} prompts, {len(bodies)} passages, '
        f'{len(practice.groups)} practice groups and {len(stems)} tandem stems'
    )
