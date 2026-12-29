"""Private-data-free checks for the paired arithmetic diagnostic."""

import operator
import re
import time
from collections import Counter
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import pytest

from arithmetic import campaign, suite
from benchmark_eval.tasks import input_text


def test_one_quantity_changes_and_gold_is_independent():
    operations = {'add': operator.add, 'subtract': operator.sub, 'multiply': operator.mul, 'divide': Fraction}
    counts = Counter()
    seen = set()
    for _, op, (a, b) in suite.problems():
        edits = [i for i in range(2) if a[i] != b[i]]
        assert len(edits) == 1 and a[2] != b[2]
        changed = edits[0]
        assert len(str(a[changed])) == len(str(b[changed]))
        counts[op, changed, a[2] < b[2]] += 1
        for x, y, z in (a, b):
            assert operations[op](x, y) == z and z >= 2 and z not in (x, y)
            identity = (op, *sorted((x, y))) if op in ('add', 'multiply') else (op, x, y)
            assert identity not in seen
            seen.add(identity)
        for style in suite.FORMATS:
            prompts = [suite.prompt(op, style, *t[:2]) for t in (a, b)]
            assert re.sub(r'\d+', '', prompts[0]) == re.sub(r'\d+', '', prompts[1])
            for text, fact in zip(prompts, (a, b), strict=True):
                assert tuple(map(int, re.findall(r'\d+', text))) == fact[:2]
    assert len(counts) == 16 and set(counts.values()) == {8}


def test_questions_reproducible_without_references():
    tasks = suite.suite()
    assert tasks == suite.suite()
    assert len({t['id'] for t in tasks}) == len({t['prompt'] for t in tasks}) == 512
    assert all('reference' not in t and input_text(t) == t['prompt'] for t in tasks)
    assert suite.controls() == dict(
        constant=dict(items=512, correct=22, pairs=256, both=0),
        oracle=dict(items=512, correct=512, pairs=256, both=256),
    )


def response(text, n=1, stop='eos'):
    return dict(text=text, generated_tokens=n, stop_reason=stop)


@pytest.mark.parametrize(
    'text,expected',
    [
        ('42', 42),
        ('work\nFinal answer: 42.0', 42),
        ('42 beads', None),
        ('Final answer: 42\nFinal answer: 42', None),
        ('42 or 43', None),
        ('NaN', None),
        ('', None),
    ],
)
def test_exact_numeric_extraction(text, expected):
    assert suite.parse(response(text)) == expected


def test_invalid_or_truncated_output():
    assert suite.parse(response('42', suite.LIMIT, 'output_limit')) is None
    for row in (response('42', suite.LIMIT), response('42', 1, 'output_limit'), response('42', -1)):
        with pytest.raises(ValueError):
            suite.parse(row)


def test_paired_denominators_and_alignment():
    keys = {}
    for key, _, pair in suite.problems():
        for style in suite.FORMATS:
            for i, fact in enumerate(pair):
                keys[f'{key}-{style}-{i}'] = fact[2]
    rows = [dict(id=t['id'], source=t['source'], **response(str(keys[t['id']]))) for t in suite.suite()]
    rows[0].update(response('0'))
    rows[1].update(response(rows[1]['text'], suite.LIMIT, 'output_limit'))
    report, answers = suite.summarize(rows)
    assert report['totals']['both'] == sum(answers.values()) == 254
    assert report['totals']['correct'] == 510 and report['totals']['cutoffs'] == 1
    assert report['correct_in_both_formats'] == 126
    assert all(c['items'] == 64 for c in report['by_cell'].values())
    with pytest.raises(ValueError, match='identity'):
        suite.summarize(rows[::-1])
    with pytest.raises(ValueError):
        suite.summarize(rows[:-1])


def test_stop_and_deadline_prevent_child(tmp_path, monkeypatch):
    monkeypatch.setattr('screening.launch.admission', lambda: None)
    auth = dict(deadline=time.time() + 60, end_monotonic=time.monotonic() + 60)
    with pytest.raises(ValueError, match='budget'):
        campaign.start(tmp_path, 'digest', campaign.CAP + 1)
    with pytest.raises(ValueError, match='deadline'):
        campaign.phase(tmp_path, 'base', 'digest', dict(auth, end_monotonic=0), None)
    (tmp_path / 'STOP').touch()
    with pytest.raises(ValueError, match='STOP'):
        campaign.phase(tmp_path, 'base', 'digest', auth, None)


def test_failed_phase_closes_whole_attempt(tmp_path, monkeypatch):
    plan = dict(plans={arm: arm for arm in campaign.ARMS})
    monkeypatch.setattr(campaign, 'validate', lambda *a, **kw: plan)
    monkeypatch.setattr(campaign, 'GPULease', nullcontext)
    monkeypatch.setattr(campaign, 'admission', lambda: None)
    monkeypatch.setattr(campaign, 'check', lambda *args: None)
    calls = []

    def fake(run, arm, *args):
        calls.append(arm)
        if arm == 'A':
            raise RuntimeError('interrupted')

    monkeypatch.setattr(campaign, 'phase', fake)
    with pytest.raises(RuntimeError, match='interrupted'):
        campaign.start(tmp_path, 'digest', campaign.CAP)
    assert calls == ['base', 'A'] and (tmp_path / 'STOP').exists()
    assert campaign.read(tmp_path / 'status.json')['completed'] == ['base']
    with pytest.raises(FileExistsError):
        campaign.start(tmp_path, 'digest', campaign.CAP)
    assert calls == ['base', 'A']


def test_remaining_budget_and_monitored_launcher(tmp_path, monkeypatch):
    (tmp_path / 'base').mkdir()
    campaign.write(tmp_path / 'base/status.json', dict(generation_coverage_complete=True))
    monkeypatch.setattr(campaign, 'check', lambda *a: None)
    calls = []

    def spawn(args, **kw):
        calls.append(args)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(campaign.subprocess, 'Popen', spawn)
    campaign.phase(
        tmp_path,
        'base',
        'digest',
        dict(deadline=time.time() + 60, end_monotonic=time.monotonic() + 30),
        SimpleNamespace(child_options=lambda: {}),
    )
    (command,) = calls
    assert command[2:4] == ['benchmark_eval.launch', '--start']
    assert 0 < int(command[-1]) <= 27


def test_synthetic_audit_and_tamper_detection(tmp_path, saved_model, monkeypatch):
    """Use miniature fixture weights and fabricated journals, never the live plans."""
    import json

    from benchmark_eval.results import compact, report, score_response
    from benchmark_eval.storage import sha, write

    model, tokenizer, _ = saved_model
    checkpoint = model / 'checkpoint-0000007/model.safetensors'
    config = campaign.read(model / 'config.json')
    config['model']['context'] = 1024
    write(model / 'config.json', config)
    write(checkpoint.parent / 'model_config.json', config['model'])
    monkeypatch.setattr(campaign, 'MODEL', model)
    monkeypatch.setattr(campaign, 'original_inputs', lambda: {})
    monkeypatch.setattr(campaign, 'isolation', lambda tasks: 2343583)
    monkeypatch.setattr(
        campaign, 'checkpoints', lambda: {a: (checkpoint, sha(checkpoint)) for a in campaign.ARMS}
    )
    monkeypatch.setattr(campaign, 'resources', lambda *_: {})
    run = tmp_path / 'mock'
    frozen = campaign.build(run)
    digest = frozen['plan_sha256']
    with pytest.raises(ValueError, match='hash mismatch'):
        campaign.validate(run, 'wrong')
    start = 1800000000
    write(
        run / 'AUTHORIZATION.json',
        dict(
            start=start,
            deadline=start + campaign.CAP,
            plan_sha256=digest,
            explicit_start=True,
            automatic_retry=False,
            budget_seconds=campaign.CAP,
        ),
    )
    write(
        run / 'status.json',
        dict(
            status='completed',
            completed=list(campaign.ARMS),
            deadline=start + campaign.CAP,
            heartbeat=start + 60,
        ),
    )
    for i, arm in enumerate(campaign.ARMS):
        folder = run / arm
        plan = campaign.read(folder / 'plan.json')
        key = frozen['plans'][arm]
        tasks = suite.suite()
        rows = []
        for j, t in enumerate(tasks):
            n = len(tokenizer.encode('<bos><question>\n' + input_text(t) + '\n<answer>\n').ids)
            row = dict(
                index=j,
                source=t['source'],
                id=t['id'],
                actual_prompt_tokens=n,
                allocation=campaign.Settings(**campaign.PROFILE).allocation(n),
                **response('0'),
            )
            row['grade'] = score_response(t, row, None)
            rows.append(row)
        path = folder / 'responses.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        report(folder, plan, [compact(r) for r in rows], 'completed', key, sha(path))
        began = campaign.timestamp(start + i * 10 + 1)
        end = campaign.timestamp(start + i * 10 + 8)
        deadline = campaign.timestamp(start + 500)
        write(
            folder / 'AUTHORIZATION.json',
            dict(
                plan_sha256=key,
                explicit_start=True,
                no_automatic_retry=True,
                authorized_at=began,
                deadline=deadline,
                budget_seconds=499 - i * 10,
            ),
        )
        write(
            folder / 'status.json',
            dict(
                status='completed',
                phase='finished',
                started=began,
                deadline=deadline,
                heartbeat=end,
                completed_tasks=512,
                total_tasks=512,
                generation_coverage_complete=True,
            ),
        )
        write(folder / 'RUN_CONDITIONS.json', dict(available_ram=16 * 2**30))
        timing = folder / 'performance/mock/timings.json'
        timing.parent.mkdir(parents=True)
        write(
            timing,
            dict(
                mode='light',
                status='completed',
                errors=[],
                metadata=dict(module='benchmark_eval.runner', arguments=[key]),
            ),
        )
    result = campaign.audit(run, digest)
    assert result['paired_E_vs']['B']['both_missed'] == 256
    assert result['arms']['base']['totals']['unchanged'] == 256
    assert 'prompt' not in json.dumps(result)
    with pytest.raises(ValueError, match='used'):
        campaign.validate(run, digest, unused=True)
    path = run / 'base/responses.jsonl'
    path.write_text(path.read_text().replace('"text": "0"', '"text": "1"', 1))
    with pytest.raises(ValueError, match='digest mismatch'):
        campaign.audit(run, digest)


def test_operand_matches_count_equal_inputs_once_and_exclude_cutoffs():
    import hashlib
    import json

    from tools.arithmetic_operands import matches

    rows = []
    equal = 0
    for key, op, pair in suite.problems():
        for i, (x, y, _) in enumerate(pair):
            equal += x == y
            for style in suite.FORMATS:
                row = response(str(x)) if style == 'story' else response(str(y), suite.LIMIT, 'output_limit')
                rows.append(dict(id=f'{key}-{style}-{i}', source=op, **row))
    data = b''.join(json.dumps(row).encode() + b'\n' for row in rows)
    digest = hashlib.sha256(data).hexdigest()
    result = matches(data, digest)
    assert equal > 0
    assert result['story'] == dict(items=256, numeric=256, matches_either=256, matches_both=equal)
    assert result['equation'] == dict(items=256, numeric=0, matches_either=0, matches_both=0)
    with pytest.raises(ValueError, match='Journal changed'):
        matches(data + b'\n', digest)
