"""Check the public portion of the December 31 CPU plans without opening private inputs."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from .day_evidence import PLANS
from .overnight_evidence import ROOT, require
from .position_receipt import PLAN as POSITION

INDEX = ROOT / 'research/pinned-inputs-2026-12-31.json'
INDEX_SHA = 'c6ea634717747c047908987b891cebac034984bb9eb3d706acf6d5400da8d62b'
PLANNED = {key: (row[1], row[-1]) for key, row in PLANS.items()} | {'position': ('position', POSITION)}
# fastcycle.run.inputs() enumerates all direct Python files in these folders.
ENUMERATED = (
    'slm',
    'slm_perf',
    'screening',
    'prompt_study',
    'benchmark_eval',
    'benchmark_expansion',
    'arithmetic',
)
TOP = {'uv.lock', 'run_defaults.json', 'pyproject.toml', 'run_slm.py'}


def public(name):
    parts = Path(name).parts
    return (
        re.fullmatch(r'[A-Za-z0-9_./-]+', name)
        and '..' not in parts
        and Path(name).as_posix() == name
        and (
            name in TOP
            or (
                len(parts) == 2
                and parts[0] in (*ENUMERATED, 'fastcycle', 'tools', 'wording')
                and name.endswith('.py')
            )
            or (len(parts) == 3 and parts[0] == 'reports' and name.endswith(('.md', '.json')))
        )
    )


def reconstruct(root):
    """Read hash-verified plans on the original machine. Retain only public paths."""
    groups = defaultdict(list)
    for key, (run, expected) in sorted(PLANNED.items()):
        raw = (root / 'runs' / f'{run}-2026-12-31' / 'plan.json').read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f'{key} plan changed')
        for path, digest in json.loads(raw)['inputs'].items():
            relative = Path(path).relative_to(root)
            if relative.parts[0] in ('runs', 'data'):
                continue
            name = relative.as_posix()
            require(public(name), 'Unrecognized public input')
            groups[(name, digest)].append(key)
    by_study = defaultdict(dict)
    for (name, digest), studies in groups.items():
        by_study[','.join(studies)][name] = digest
    return dict(by_study)


def inventory(raw):
    require(hashlib.sha256(raw).hexdigest() == INDEX_SHA, 'Published input inventory changed')
    return json.loads(raw)


def check(index, root):
    root = root.resolve()
    expected = {}
    owners = {}
    for group, files in index.items():
        studies = group.split(',')
        require(studies == sorted(set(studies)) and set(studies) <= PLANNED.keys(), 'Unknown study')
        for name, digest in files.items():
            require(
                public(name) and name not in expected and re.fullmatch('[a-f0-9]{64}', digest),
                'Unsafe or duplicate input',
            )
            expected[name] = digest
            owners[name] = group
    issues = []
    for name, digest in sorted(expected.items()):
        path = root / name
        try:
            if path.is_symlink() or path.resolve() != path or not path.is_file():
                issues.append(f'{name} missing or linked ({owners[name]})')
            elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                issues.append(f'{name} changed ({owners[name]})')
        except (OSError, RuntimeError):
            issues.append(f'{name} unreadable ({owners[name]})')
    for folder in ENUMERATED:
        if (root / folder).is_symlink():
            issues.append(f'{folder} linked module inventory')
            continue
        for path in sorted((root / folder).glob('*.py')):
            name = path.relative_to(root).as_posix()
            if name not in expected:
                issues.append(f'{name} added to frozen module inventory')
    require(not issues, 'CPU study input drift:\n' + '\n'.join(issues))
    return owners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--local', action='store_true', help='Also reconstruct the index from the original plans'
    )
    parser.add_argument('--owners', metavar='FILE', help='Show studies pinning a repository-relative input')
    args = parser.parse_args()
    index = inventory(INDEX.read_bytes())
    if args.local:
        require(index == reconstruct(ROOT), 'Public index differs from original plans')
    owners = check(index, ROOT)
    print(f'Verified {len(owners)} public inputs across {len(PLANNED)} CPU plans')
    if args.owners:
        print(owners.get(args.owners, 'Not in these plans. Other historical restrictions may apply.'))


if __name__ == '__main__':
    main()
