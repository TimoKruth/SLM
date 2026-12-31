import json

import pytest

from tools import experiment_log as log


@pytest.fixture
def entry(tmp_path):
    protocol = tmp_path / 'reports/sample/PROTOCOL.md'
    protocol.parent.mkdir(parents=True)
    protocol.write_text('Measure latency at a fixed token count.')
    return dict(
        id='cache-test',
        when='2026-12-30 20:24',
        origin='prospective',
        scope='engineering',
        status='planned',
        question='Does caching speed up decoding?',
        method='Match token counts against an uncached control.',
        result='Pending',
        decision='Pending',
        evidence=['reports/sample/PROTOCOL.md'],
        runs=['cache-a'],
    )


def save(root, entry):
    (root / 'research').mkdir(exist_ok=True)
    (root / 'research/experiments.json').write_text(json.dumps([entry]))


def test_registration_and_closeout(tmp_path, entry):
    save(tmp_path, entry)
    log.check(tmp_path, write=True)
    log.check(tmp_path, ready='cache-test')
    with pytest.raises(ValueError, match='planned experiment'):
        log.check(tmp_path, ready='another')
    entry.update(
        status='completed', result='Median time fell from 3 to 2 s.', decision='Repeat on longer prompts.'
    )
    with pytest.raises(ValueError, match='missing result evidence'):
        log.validate([entry], tmp_path)
    (tmp_path / 'reports/sample/aggregate.json').write_text('{}')
    entry['evidence'].append('reports/sample/aggregate.json')
    save(tmp_path, entry)
    with pytest.raises(ValueError, match='Stale'):
        log.check(tmp_path)
    log.check(tmp_path, write=True)
    with pytest.raises(ValueError, match='planned experiment'):
        log.check(tmp_path, ready='cache-test')
    assert '[aggregate.json](reports/sample/aggregate.json)' in (tmp_path / 'EXPERIMENTS.md').read_text()


@pytest.mark.parametrize(
    'path', ['reports/other/FAILED.md', 'plans/unused/plan.json', 'fastcycle/study_new.py']
)
def test_unregistered_evidence_fails_even_in_existing_study(tmp_path, entry, path):
    f = tmp_path / path
    f.parent.mkdir(exist_ok=True, parents=True)
    f.touch()
    with pytest.raises(ValueError, match='Unregistered evidence'):
        log.validate([entry], tmp_path)


@pytest.mark.parametrize(
    'change',
    [
        dict(when='2026-02-29'),
        dict(when='2026-01-01 25:00'),
        dict(result='Unmeasured'),
        dict(decision=''),
        dict(status='completed'),
        dict(origin='backfill'),
        dict(runs=[]),
        dict(evidence=[]),
        dict(evidence=['reports/sample/missing.md']),
        dict(evidence=['runs/private.json']),
    ],
)
def test_bad_entry(tmp_path, entry, change):
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs/private.json').write_text('{}')
    with pytest.raises(ValueError):
        log.validate([entry | change], tmp_path)


def test_identity_and_date_order(tmp_path, entry):
    for changes in ({}, {'id': 'other'}, {'id': 'other', 'runs': ['run-b'], 'when': '2026-01-01'}):
        with pytest.raises(ValueError):
            log.validate([entry, entry | changes], tmp_path)


def test_local_round_trip_and_unknown_nested_run(tmp_path, entry):
    run = tmp_path / 'runs/cache-a'
    run.mkdir(parents=True)
    (run / 'plan.json').write_text('{}')
    owners = log.validate([entry], tmp_path)
    log.check_local(tmp_path, owners)
    (run / 'status.json').write_text('{"status":"running"}')
    with pytest.raises(ValueError, match='start markers'):
        log.check_local(tmp_path, owners)
    entry['status'] = 'running'
    log.check_local(tmp_path, owners)
    (run / 'status.json').write_text('{"status":"stopped"}')
    with pytest.raises(ValueError, match='close the finished run'):
        log.check_local(tmp_path, owners)
    entry.update(status='interrupted', result='Stopped on power loss.', decision='No endpoint.')
    log.check_local(tmp_path, log.validate([entry], tmp_path))
    unknown = tmp_path / 'runs/unregistered/phase'
    unknown.mkdir(parents=True)
    (unknown / 'plan.json').write_text('{}')
    with pytest.raises(ValueError, match='Unregistered local run'):
        log.check_local(tmp_path, owners)


def test_public_log_and_research_brief_references():
    import re

    log.check()
    brief = (log.ROOT / 'research/README.md').read_text()
    register = json.loads((log.ROOT / 'research/experiments.json').read_bytes())
    for target in re.findall(r'\]\(([^)]+)\)', brief):
        if target.startswith('https://'):
            continue
        path, _, anchor = target.partition('#')
        assert (log.ROOT / 'research' / path).is_file()
        if path.endswith('EXPERIMENTS.md') and anchor:
            assert anchor in {row['id'] for row in register}


@pytest.mark.parametrize('marker', ['STOP', 'AUTHORIZATION.json', 'status.json', 'nested/results.json'])
def test_planned_entry_cannot_hide_a_used_or_stopped_run(tmp_path, entry, marker):
    save(tmp_path, entry)
    log.check(tmp_path, write=True)
    run = tmp_path / 'runs/cache-a'
    run.mkdir(parents=True)
    (run / 'plan.json').write_text('{}')
    log.check(tmp_path, ready='cache-test')
    path = run / marker
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match='prior run evidence'):
        log.check(tmp_path, ready='cache-test')
    if marker != 'STOP':
        with pytest.raises(ValueError, match='start markers'):
            log.check(tmp_path, local=True)


def test_empty_id_and_linked_run_folder_cannot_pass_preflight(tmp_path, entry):
    save(tmp_path, entry)
    log.check(tmp_path, write=True)
    with pytest.raises(ValueError, match='planned experiment'):
        log.check(tmp_path, ready='')
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs/cache-a').symlink_to(tmp_path / 'missing')
    with pytest.raises(ValueError, match='symlink'):
        log.check(tmp_path, ready='cache-test')


def test_same_day_start_order_across_untimed_entries(tmp_path, entry):
    rows = [
        entry | dict(id=f'run-{i}', runs=[f'one-{i}'], when=f'2026-12-30{clock}')
        for i, clock in enumerate((' 20:24:30–21:00:00', '', ' 20:25'))
    ]
    log.validate(rows, tmp_path)
    rows[-1]['when'] = '2026-12-30 20:24:29'
    with pytest.raises(ValueError, match='start order'):
        log.validate(rows, tmp_path)
