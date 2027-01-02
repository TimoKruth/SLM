"""Protect full prompts and normalized stems without reading ranking labels or outputs."""

import hashlib
import json

from screening.prepare import need

from . import retired_passage, retired_tandem, study_precision


def exclusions():
    retired, practice, stems = retired_passage.exclusions()
    receipt = json.loads((study_precision.REPORT / 'preparation.json').read_bytes())
    path = study_precision.RUN / 'retire.json'
    need(path.resolve() == path, 'Linked panel')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == receipt['retire_sha256'], 'Changed panel')
    rows = json.loads(raw)
    panels, new = retired_tandem.extend(retired, rows, receipt['coverage']['items'])
    need(len(new) == len(rows) and stems.isdisjoint(new), 'Reused choice stem')
    return panels, practice, stems | new


if __name__ == '__main__':
    (groups, prompts, bodies), practice, stems = exclusions()
    print(
        f'Protected {len(groups)} groups, {len(prompts)} prompts, {len(bodies)} passages, '
        f'{len(practice.groups)} practice groups and {len(stems)} choice stems'
    )
