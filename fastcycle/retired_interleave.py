"""Combine both January question inventories with the historical exclusion sets."""

import hashlib
import json

from benchmark_eval.prepare import ROOT
from screening.prepare import need

from . import retired_clues, retired_panels, retired_practice


def exclusions():
    retired = retired_panels.exclusions()
    examples = list(retired_practice._read(ROOT))
    for study in ('clues-2027-01-01', 'interleave-2027-01-01'):
        receipt = json.loads((ROOT / 'reports' / study / 'preparation.json').read_bytes())
        path = ROOT / 'runs' / study / 'retire.json'
        need(path.resolve() == path, 'Linked question inventory')
        raw = path.read_bytes()
        need(hashlib.sha256(raw).hexdigest() == receipt['retire_sha256'], 'Changed question inventory')
        retired, questions = retired_clues.extend(retired, json.loads(raw), receipt['coverage']['retired'])
        examples.extend(questions)
    return retired, retired_practice.Exclusions(examples)


if __name__ == '__main__':
    (groups, prompts, bodies), practice = exclusions()
    print(
        f'Protected {len(groups)} groups, {len(prompts)} prompts, {len(bodies)} passages and {len(practice.groups)} practice groups'
    )
