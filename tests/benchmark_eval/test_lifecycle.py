"""CPU regressions for cancellation, persistence and failure reporting."""

import json
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark_eval import results, runner
from benchmark_eval.backends import OwnedBackend
from benchmark_eval.prepare import sha


@pytest.fixture
def run_environment(make_plan, monkeypatch):
    run, digest = make_plan([dict(id='1', source='toy', kind='text', prompt='Say yes', reference='yes')])
    events = []

    class Backend:
        def __init__(self, *_):
            pass

        def start(self):
            events.append('start')

        def generate(self, _):
            return dict(text='yes', stop_reason='eos')

        def close(self):
            events.append('close')

    caffeine = object()
    monkeypatch.setattr(runner, 'SLM', Backend)
    monkeypatch.setattr(runner, 'admission', lambda: None)
    monkeypatch.setattr(runner, 'GPULease', lambda: nullcontext(None))
    monkeypatch.setattr(runner.psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3))
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: caffeine)
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **kw: 'AC Power')
    monkeypatch.setattr(
        runner,
        'stop_process',
        lambda process: events.append('caffeine_closed') if process is caffeine else None,
    )
    return run, digest, Backend, events


def test_finished_generation_disarms_task_deadline_during_grading(run_environment, monkeypatch):
    run, digest, _, events = run_environment
    original = results.grade

    def slow_grade(*args):
        time.sleep(1.1)  # Longer than generation's one-second cap.
        return original(*args)

    monkeypatch.setattr(results, 'grade', slow_grade)
    runner.execute(run, digest, 20)
    assert json.loads((run / 'status.json').read_text())['status'] == 'completed'
    assert 'caffeine_closed' in events


def test_cleanup_failure_preserves_original_error_and_other_cleanup(run_environment, monkeypatch):
    run, digest, backend, events = run_environment
    signals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def broken_generate(*_):
        raise ValueError('generation failed')

    def broken_close(*_):
        raise RuntimeError('cleanup failed')

    monkeypatch.setattr(backend, 'generate', broken_generate)
    monkeypatch.setattr(backend, 'close', broken_close)
    with pytest.raises(ValueError, match='generation failed'):
        runner.execute(run, digest, 20)
    status = json.loads((run / 'status.json').read_text())
    assert status['status'] == 'paused' and status['error'] == 'generation failed'
    assert any('cleanup failed' in error for error in status['cleanup_errors'])
    assert (run / 'STOP').exists() and (run / 'summary.json').exists()
    assert 'caffeine_closed' in events
    assert all(signal.getsignal(sig) == handler for sig, handler in signals.items())


def test_reporting_failure_still_saves_terminal_state(run_environment, monkeypatch):
    run, digest, _, events = run_environment

    def broken_report(*_):
        raise OSError('report disk failure')

    monkeypatch.setattr(runner, 'report', broken_report)
    with pytest.raises(OSError, match='report disk failure'):
        runner.execute(run, digest, 20)
    assert json.loads((run / 'status.json').read_text())['status'] == 'paused'
    assert (run / 'STOP').exists() and 'caffeine_closed' in events


def test_partial_results_survive_second_task_failure(run_environment, monkeypatch):
    run, _, backend, _ = run_environment
    plan = json.loads((run / 'plan.json').read_text())
    suite = Path(plan['suite'])
    tasks = json.loads(suite.read_text())
    tasks.append(dict(tasks[0], id='2', source='unreached'))
    suite.write_text(json.dumps(tasks))
    from benchmark_eval.prepare import build_plan

    plan, _ = build_plan(plan['profile'], suite, model_dir=plan['model_dir'], checkpoint=plan['checkpoint'])
    (run / 'plan.json').write_text(json.dumps(plan))

    def generate(self, task):
        if task['id'] == '2':
            raise RuntimeError('second request failed')
        return dict(text='yes', stop_reason='eos')

    monkeypatch.setattr(backend, 'generate', generate)
    with pytest.raises(RuntimeError, match='second request failed'):
        runner.execute(run, sha(run / 'plan.json'), 20)
    assert len((run / 'responses.jsonl').read_text().splitlines()) == 1
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['attempted'] == summary['remaining'] == 1
    assert summary['by_source']['unreached']['attempted'] == 0
    assert summary['by_source']['unreached']['selected'] == 1


def test_task_wall_deadline_survives_a_stalled_monotonic_clock(run_environment, monkeypatch):
    run, digest, backend, _ = run_environment
    wall = [time.time()]
    monkeypatch.setattr(runner, 'time', SimpleNamespace(monotonic=time.monotonic, time=lambda: wall[0]))

    def generate(*_):
        wall[0] += 2  # One-second task exceeded, but whole-run cap has not.
        return dict(text='yes', stop_reason='eos')

    monkeypatch.setattr(backend, 'generate', generate)
    with pytest.raises(TimeoutError, match='budget exhausted'):
        runner.execute(run, digest, 20)
    assert json.loads((run / 'summary.json').read_text())['attempted'] == 0


def test_stop_during_generation_never_scores_the_inflight_answer(run_environment, monkeypatch):
    run, digest, backend, _ = run_environment

    def generate(*_):
        (run / 'STOP').write_text('User stop')
        return dict(text='yes', stop_reason='eos')

    monkeypatch.setattr(backend, 'generate', generate)
    with pytest.raises(RuntimeError, match='User stop'):
        runner.execute(run, digest, 20)
    assert json.loads((run / 'summary.json').read_text())['attempted'] == 0
    assert (run / 'responses.jsonl').read_text() == ''


def test_prior_start_marker_rechecked_after_lease_acquisition(run_environment, monkeypatch):
    run, digest, _, events = run_environment

    class Lease:
        def __enter__(self):
            (run / 'AUTHORIZATION.json').write_text('{}')

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(runner, 'GPULease', Lease)
    with pytest.raises(ValueError, match='Existing or stopped'):
        runner.execute(run, digest, 20)
    assert not events and not (run / 'status.json').exists()


def test_cleanup_failure_after_complete_answers_is_not_success(run_environment, monkeypatch):
    run, digest, backend, events = run_environment

    def broken_close(*_):
        raise RuntimeError('cleanup failed')

    monkeypatch.setattr(backend, 'close', broken_close)
    with pytest.raises(RuntimeError, match='cleanup failed'):
        runner.execute(run, digest, 20)
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['attempted'] == 1 and summary['status'] == 'incomplete'
    assert not summary['generation_coverage_complete']
    assert 'caffeine_closed' in events


@pytest.mark.parametrize('budget', [True, 1.5, float('nan'), float('inf'), 0, -1])
def test_invalid_budget_rejected_before_admission(run_environment, budget):
    run, digest, _, events = run_environment
    with pytest.raises(ValueError, match='wall budget'):
        runner.execute(run, digest, budget)
    assert events == [] and not (run / 'status.json').exists()


def test_cancel_before_start_prevents_child_creation(tmp_path):
    backend = OwnedBackend({}, tmp_path, SimpleNamespace(child_options=lambda: {}))
    backend.close()
    with pytest.raises(RuntimeError, match='cancelled'):
        backend.spawn([sys.executable, '-c', 'raise AssertionError("must not run")'])
    assert backend.process is None


def test_cancel_during_spawn_reaps_published_child(tmp_path, monkeypatch):
    backend = OwnedBackend({}, tmp_path, SimpleNamespace(child_options=lambda: {}))
    creating, release = threading.Event(), threading.Event()
    real_popen = subprocess.Popen

    def slow_spawn(*args, **kwargs):
        creating.set()
        assert release.wait(3)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', slow_spawn)
    starter = threading.Thread(
        target=lambda: backend.spawn([sys.executable, '-c', 'import time; time.sleep(30)'])
    )
    closer = threading.Thread(target=backend.close)
    try:
        starter.start()
        assert creating.wait(3)
        closer.start()
        release.set()
        starter.join(5)
        closer.join(5)
        assert not starter.is_alive() and not closer.is_alive()
        assert backend.process is not None and backend.process.poll() is not None
    finally:
        release.set()
        starter.join(5)
        backend.close()


def test_hash_verification_checks_cancellation_between_chunks(tmp_path):
    path = tmp_path / 'input'
    path.write_bytes(b'x' * 16 * 1024**2)
    calls = []

    def check():
        calls.append(True)
        if len(calls) == 2:
            raise TimeoutError('cancelled hashing')

    with pytest.raises(TimeoutError, match='cancelled hashing'):
        sha(path, check=check)
    assert len(calls) == 2


def test_saved_evidence_replays_without_inference_and_detects_corruption(
    run_environment, monkeypatch, capsys
):
    from benchmark_eval.audit import main

    run, digest, backend, _ = run_environment
    secret = 'long private model reasoning'
    monkeypatch.setattr(backend, 'generate', lambda *_: dict(text='yes', thinking=secret, stop_reason='eos'))
    runner.execute(run, digest, 20)
    args = ['--run', str(run), '--plan-sha256', digest]
    before = {p: p.read_bytes() for p in run.iterdir()}
    assert main(args) == 0
    assert secret not in capsys.readouterr().out
    assert all(p.read_bytes() == value for p, value in before.items())
    assert all((p.stat().st_mode & 0o077) == 0 for p in run.iterdir())
    journal = run / 'responses.jsonl'
    for old, new, error in [
        (secret, 'changed', 'digest'),
        ('"yes"', '"no"', 'Grade mismatch'),
        ('"index": 0', '"index": 1', 'identity mismatch'),
    ]:
        journal.write_bytes(before[journal].replace(old.encode(), new.encode()))
        assert main(args) == 2
        assert error in capsys.readouterr().out
    journal.write_bytes(before[journal][:-1])
    assert main(args) == 2
    assert 'truncated' in capsys.readouterr().out
    journal.write_bytes(before[journal])
    (run / 'REPORT.md').write_text('incorrect')
    assert main(args) == 2
    assert 'Report differs' in capsys.readouterr().out


def test_auditable_pause_is_never_complete(run_environment, monkeypatch):
    from benchmark_eval.audit import main

    run, digest, backend, _ = run_environment

    def fail(*_):
        raise RuntimeError('No answer')

    monkeypatch.setattr(backend, 'generate', fail)
    with pytest.raises(RuntimeError, match='No answer'):
        runner.execute(run, digest, 20)
    assert main(['--run', str(run), '--plan-sha256', digest]) == 1


@pytest.mark.parametrize('change', ['suite_pin', 'checkpoint_pin', 'settings', 'counts', 'preflight'])
def test_omissions_are_refused_even_when_plan_hash_is_updated(run_environment, change):
    from benchmark_eval.inspect import inspect_plan

    run, _, _, events = run_environment
    path = run / 'plan.json'
    plan = json.loads(path.read_text())
    if change.endswith('_pin'):
        del plan['inputs'][plan[change.removesuffix('_pin')]]
    elif change == 'settings':
        plan['settings']['task_seconds'] += 10
    elif change == 'counts':
        plan['source_counts'] = {}
    else:
        plan['preflight']['supported'] += 1
    path.write_text(json.dumps(plan))
    assert not inspect_plan(run)['checked_inputs_valid']
    with pytest.raises(ValueError, match='inconsistent'):
        runner.execute(run, sha(path), 20)
    assert 'start' not in events


def test_replaced_plan_before_lease_is_never_executed(run_environment, monkeypatch):
    run, digest, _, events = run_environment

    def replace():
        (run / 'plan.json').write_text('{}')

    monkeypatch.setattr(runner, 'admission', replace)
    with pytest.raises(ValueError, match='hash mismatch'):
        runner.execute(run, digest, 20)
    assert not events and not (run / 'status.json').exists()


@pytest.mark.parametrize(
    'name', ['REPORT.md', 'summary.json', 'RUN_CONDITIONS.json', 'worker.log', 'residency.json']
)
def test_residual_evidence_cannot_be_overwritten(run_environment, name):
    run, digest, _, events = run_environment
    (run / name).write_text('previous evidence')
    with pytest.raises(ValueError, match='Existing or stopped'):
        runner.execute(run, digest, 20)
    assert (run / name).read_text() == 'previous evidence' and not events


def test_failed_atomic_write_retains_last_status(tmp_path, monkeypatch):
    from benchmark_eval import storage

    path = tmp_path / 'status.json'
    storage.write(path, {'completed_tasks': 1})

    def fail(*_):
        raise OSError('disk full')

    monkeypatch.setattr(storage.os, 'replace', fail)
    with pytest.raises(OSError, match='disk full'):
        storage.write(path, {'completed_tasks': 2})
    assert json.loads(path.read_text()) == {'completed_tasks': 1}
    assert list(tmp_path.iterdir()) == [path]


def test_launcher_rejects_bad_requests_before_monitoring(run_environment):
    from benchmark_eval.launch import main

    run, digest, _, events = run_environment
    for extra in [[], ['--sta'], ['--start', '--unexpected']]:
        with pytest.raises(SystemExit) as exc:
            main(['--run', str(run), '--plan-sha256', digest, '--budget-seconds', '10', *extra])
        assert exc.value.code == 2
    assert not events and not (run / 'performance').exists()


@pytest.mark.parametrize('stale', [True, False])
def test_real_monitoring_path_with_synthetic_backend(make_plan, monkeypatch, stale):
    """Run the actual import hook with a synthetic plan and mocked macOS admission."""
    import slm_perf.gpu_lease
    from benchmark_eval import backends, launch
    from slm_perf import __main__ as monitoring

    run, digest = make_plan([dict(id='1', source='toy', kind='text', prompt='Say yes', reference='yes')])
    plan = json.loads((run / 'plan.json').read_text())
    if stale:
        Path(plan['profile']).write_text('{}')
    monkeypatch.delitem(sys.modules, 'benchmark_eval.runner')
    monkeypatch.setattr(monitoring, 'environment', lambda: {})
    monkeypatch.setattr(monitoring, 'active_jobs', lambda: [])
    monkeypatch.setattr(slm_perf.gpu_lease, 'GPULease', lambda: nullcontext(None))
    monkeypatch.setattr(runner.psutil, 'process_iter', lambda *_: [])
    monkeypatch.setattr(
        runner.psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3, total=64 * 1024**3)
    )
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *_args, **_kw: 'AC Power')

    class Synthetic:
        def __init__(self, *_):
            pass

        def start(self):
            assert not stale

        def generate(self, _):
            return dict(text='yes', stop_reason='eos')

        def close(self):
            pass

    monkeypatch.setattr(backends, 'SLM', Synthetic)
    home = run.parent
    monkeypatch.setattr(Path, 'home', lambda: home)
    database = home / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    database.parent.mkdir(parents=True)
    with runner.sqlite3.connect(database) as db:
        db.execute('create table samples (ts real)')
        db.execute('insert into samples values (?)', (time.time(),))
    args = ['--run', str(run), '--start', '--plan-sha256', digest, '--budget-seconds', '10']
    if stale:
        with pytest.raises(TypeError, match='context_tokens'):
            launch.main(args)
        assert (run / 'STOP').exists() and not (run / 'responses.jsonl').exists()
    else:
        from benchmark_eval.audit import audit

        launch.main(args)
        assert audit(run, digest)['verified_responses'] == 1
    assert any((run / 'performance').glob('*/*.json'))


def test_worker_rejects_unsupervised_invocation_before_reading_model(tmp_path, monkeypatch):
    from benchmark_eval.backends import slm_worker
    from slm_perf.gpu_lease import FD_ENV

    monkeypatch.delenv(FD_ENV, raising=False)
    with pytest.raises(RuntimeError, match='supervised GPU lease'):
        slm_worker(tmp_path, 'invalid')


def test_mismatched_budget_cannot_be_audited_as_complete(run_environment):
    from benchmark_eval.audit import audit

    run, digest, _, _ = run_environment
    runner.execute(run, digest, 20)
    path = run / 'AUTHORIZATION.json'
    auth = json.loads(path.read_text())
    auth['budget_seconds'] = 300
    path.write_text(json.dumps(auth))
    with pytest.raises(ValueError, match='time window'):
        audit(run, digest)
