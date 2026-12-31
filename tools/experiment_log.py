"""Validate the public research register and render its chronological reading copy."""

import argparse
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    'id',
    'when',
    'origin',
    'scope',
    'status',
    'question',
    'method',
    'result',
    'decision',
    'evidence',
    'runs',
}
SCOPES = {
    'training',
    'development',
    'pilot',
    'diagnostic',
    'recall',
    'confirmation',
    'synthetic',
    'internal',
    'external',
    'engineering',
    'preparation',
}
OPEN = {'planned', 'running'}
START_MARKERS = {'status.json', 'authorization.json', 'result.json', 'results.json'}
STATES = OPEN | {'completed', 'partial', 'interrupted', 'failed', 'prepared', 'unstarted', 'cancelled'}
CLOCK = r'(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?'
SLUG = r'[a-z0-9]+(?:-[a-z0-9]+)*'


def require(valid, message):
    if not valid:
        raise ValueError(message)


def inventory(root):
    for pattern in ('reports/**/*', 'plans/**/*', 'fastcycle/study_*.py'):
        for path in root.glob(pattern):
            if path.is_file() and not path.name.startswith('.'):
                yield path.relative_to(root).as_posix()


def validate(rows, root=ROOT):
    require(isinstance(rows, list) and rows, 'Expected a nonempty experiment register')
    ids, links, owners = set(), set(), {}
    previous = date.min
    previous_start = ''
    for i, row in enumerate(rows, 1):
        require(isinstance(row, dict) and set(row) == FIELDS, f'Entry {i} has missing or extra fields')
        for field in FIELDS - {'evidence', 'runs'}:
            value = row[field]
            require(
                isinstance(value, str) and value.strip() and '\n' not in value, f'Entry {i} needs {field}'
            )
        key = row['id']
        require(re.fullmatch(SLUG, key) and key not in ids, f'Invalid or duplicate ID {key}')
        ids.add(key)
        require(
            re.fullmatch(rf'\d{{4}}-\d\d-\d\d(?: {CLOCK}(?:–{CLOCK})?)?', row['when']), f'{key}: invalid time'
        )
        day = date.fromisoformat(row['when'][:10])
        require(day >= previous, f'{key}: out of chronological order')
        previous = day
        if len(row['when']) > 10:
            start = row['when'].partition('–')[0]
            if len(start) == 16:
                start += ':00'
            require(start >= previous_start, f'{key}: out of chronological start order')
            previous_start = start
        require(row['scope'] in SCOPES and row['status'] in STATES, f'{key}: invalid scope or status')
        require(row['origin'] in {'backfill', 'prospective', 'post-hoc'}, f'{key}: invalid origin')
        require(
            row['question'].endswith('?') and '|' not in row['question'], f'{key}: state a research question'
        )
        pending = row['status'] in OPEN
        for field in ('result', 'decision'):
            require((row[field] == 'Pending') == pending, f'{key}: inconsistent pending {field}')
            require(
                row[field].strip().lower() not in {'todo', 'tbd', 'n/a', '-'}
                and (pending or row[field].strip().lower() != 'pending'),
                f'{key}: missing {field}',
            )
        require(isinstance(row['runs'], list), f'{key}: expected a list of run names')
        for name in row['runs']:
            require(isinstance(name, str) and re.fullmatch(SLUG, name), f'{key}: invalid run name')
            require(name not in owners, f'{key}: duplicate run {name}')
            owners[name] = row
        refs = row['evidence']
        require(isinstance(refs, list) and refs, f'{key}: missing evidence')
        for ref in refs:
            require(isinstance(ref, str) and re.fullmatch(r'[A-Za-z0-9_./-]+', ref), f'{key}: invalid link')
            path = root / ref
            require(
                not Path(ref).is_absolute()
                and path.is_file()
                and path.resolve().is_relative_to(root.resolve())
                and path.relative_to(root).as_posix() == ref
                and '..' not in path.parts
                and not path.is_symlink()
                and (ref.startswith(('reports/', 'plans/', 'fastcycle/', 'slm/')) or '/' not in ref)
                and (path.suffix in {'.md', '.py', '.json', '.csv', '.txt'} or path.name == 'STOP'),
                f'{key}: missing or unsafe evidence {ref}',
            )
            links.add(ref)
        require(len(refs) == len(set(refs)), f'{key}: duplicate evidence')
        if row['origin'] == 'prospective':
            require(
                any(
                    p.startswith(('reports/', 'plans/'))
                    and p.endswith('.md')
                    and ('PROTOCOL' in p.upper() or 'PLAN' in Path(p).stem.upper())
                    for p in refs
                ),
                f'{key}: missing protocol',
            )
            if row['status'] in {'completed', 'partial'}:
                require(
                    any(
                        p.startswith('reports/')
                        and p.endswith('.json')
                        and Path(p).name not in {'preparation.json', 'plan.json'}
                        for p in refs
                    ),
                    f'{key}: missing result evidence',
                )
        if pending:
            require(row['origin'] == 'prospective' and row['runs'], f'{key}: register a prospective run')
            require(
                not any(Path(p).name == 'aggregate.json' for p in refs), f'{key}: close the scored experiment'
            )
    missing = set(inventory(root)) - links
    require(not missing, 'Unregistered evidence or study modules: ' + ', '.join(sorted(missing)))
    return owners


def check_local(root, owners):
    """Check workstation run folders without reading answers, weights or nested worker states."""
    runs = root / 'runs'
    require(runs.is_dir(), 'No local runs directory')
    for folder in runs.iterdir():
        if not folder.is_dir() or folder.is_symlink() or folder.name == 'system-resources':
            continue
        markers = {p.name.lower() for p in folder.rglob('*') if p.suffix.lower() == '.json'} & (
            START_MARKERS | {'plan.json'}
        )
        if not markers:
            continue
        require(folder.name in owners, f'Unregistered local run: {folder.name}')
        row = owners[folder.name]
        if markers & START_MARKERS:
            require(
                row['status'] not in {'prepared', 'unstarted', 'planned'},
                f'{row["id"]}: reconcile start markers',
            )
        state = folder / 'status.json'
        if state.is_file():
            observed = json.loads(state.read_bytes()).get('status')
            if observed == 'running':
                require(row['status'] == 'running', f'{row["id"]}: reconcile active run')
            elif observed in {'completed', 'failed', 'stopped', 'cancelled'}:
                require(row['status'] not in OPEN, f'{row["id"]}: close the finished run')
                require(
                    (observed == 'completed') == (row['status'] == 'completed'),
                    f'{row["id"]}: terminal status mismatch',
                )


def render(rows):
    lines = [
        '# SLM experiment log',
        '',
        '[Research brief and archive guide](research/README.md) · [How to add an entry](DEVELOPMENT.md#experiment-log) · [Editable register](research/experiments.json)',
        '',
        'Read each result against its own control. The entries include diagnostics, engineering checks and plans. Several analyze the same runs, so the entry count is not a count of independent experiments.',
        '',
        'Dates use local Central European time. A range ending earlier on the clock crosses midnight. A date alone indicates day-level evidence. Backfill means reconstructed from existing records. It makes no claim that the summary was written before the experiment.',
        '',
        '| When | Question | Scope | Status |',
        '| --- | --- | --- | --- |',
    ]
    for row in rows:
        lines.append('| {when} | [{question}](#{id}) | {scope} | {status} |'.format(**row))
    for row in rows:
        evidence = ' · '.join(f'[{Path(p).name}]({p})' for p in row['evidence'])
        lines.extend(
            [
                '',
                '## ' + row['id'],
                '',
                '**{question}**'.format(**row),
                '',
                '{when} · {scope} · {status} · {origin}'.format(**row),
                '',
                '**Method**\n',
                row['method'],
                '',
                '**Result**\n',
                row['result'],
                '',
                '**Decision and limits**\n',
                row['decision'],
                '',
                evidence,
            ]
        )
    return '\n'.join(lines) + '\n'


def check(root=ROOT, *, write=False, local=False, ready=None):
    rows = json.loads((root / 'research/experiments.json').read_bytes())
    owners = validate(rows, root)
    if local:
        check_local(root, owners)
    output = root / 'EXPERIMENTS.md'
    content = render(rows)
    if write:
        output.write_text(content, encoding='utf-8')
    require(
        output.is_file() and output.read_bytes() == content.encode(),
        'Stale EXPERIMENTS.md. Run python3 -S -m tools.experiment_log --write',
    )
    if ready is not None:
        row = next((r for r in rows if r['id'] == ready), None)
        require(row and row['status'] == 'planned', 'Expected a planned experiment ID')
        for name in row['runs']:
            folder = root / 'runs' / name
            require(not folder.is_symlink(), f'{name}: unexpected run symlink')
            if folder.exists():
                require(folder.is_dir(), f'{name}: expected a run directory')
                for path in folder.rglob('*'):
                    require(
                        path.name.lower() not in START_MARKERS | {'stop'},
                        f'{name}: STOP or prior run evidence, reconcile the register',
                    )
        print('Registration verified only. This grants no permission or resource clearance.')
    print(
        f'{len(rows)} entries, {len(owners)} run folders, {len(set(inventory(root)))} evidence files and study modules covered'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--write', action='store_true', help='Refresh EXPERIMENTS.md after editing the register'
    )
    mode.add_argument('--ready', metavar='ID', help='Check pre-run registration only')
    parser.add_argument('--local', action='store_true', help='Reconcile local run markers')
    args = parser.parse_args()
    try:
        check(write=args.write, local=args.local, ready=args.ready)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
