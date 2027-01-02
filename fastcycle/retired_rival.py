"""Protect rank questions and diagnostic draws without using references or predictions."""

import hashlib
import json

from benchmark_eval.tasks import normalized
from screening.prepare import need

from . import retired_tandem, study_rival
from .replication_panel import body_key
from .tandem_data import identity


def inventory(name, receipt):
    path = study_rival.RUN / (name + '.json')
    need(path.resolve() == path, 'Linked panel')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == receipt[name + '_sha256'], 'Changed panel')
    return json.loads(raw)


def exclusions():
    retired, practice, stems = retired_tandem.exclusions()
    receipt = json.loads((study_rival.REPORT / 'preparation.json').read_bytes())
    rows = inventory('retire', receipt)
    panels, new = retired_tandem.extend(retired, rows, receipt['coverage']['items'])
    need(len(new) == len(rows) and stems.isdisjoint(new), 'Reused choice stem')
    groups, prompts, bodies = panels
    current = {g for g, _ in rows}
    keys = {normalized(p) for _, p in rows}
    passages = {b for _, p in rows if (b := body_key(p))}
    diagnostics = inventory('diagnostic', receipt)
    need(len(diagnostics) == receipt['coverage']['diagnostic_rows'], 'Missing diagnostics')
    for g, p in diagnostics:
        body = body_key(p)
        stem = identity(p)
        need(
            g not in current and normalized(p) not in keys and stem not in new and body not in passages,
            'Diagnostic overlap',
        )
        groups.add(g)
        prompts.add(normalized(p))
        if body:
            bodies.add(body)
        if stem:
            stems.add(stem)
    return panels, practice, stems | new


if __name__ == '__main__':
    (groups, prompts, bodies), practice, stems = exclusions()
    print(
        f'Protected {len(groups)} groups, {len(prompts)} prompts, {len(bodies)} passages, '
        f'{len(practice.groups)} practice groups and {len(stems)} choice stems'
    )
