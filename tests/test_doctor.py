import json
import subprocess
import sys

from tools import doctor


def test_checkout_has_no_frozen_source_drift_or_device_import():
    script = """
import sys
from tools.doctor import frozen_inputs
issues = []
counts = frozen_inputs(False, issues)
assert counts['fresh47-2026-09-16']['checked'] == 47 and not issues, issues
assert not any(k.startswith('mlx') for k in sys.modules)
"""
    subprocess.run([sys.executable, '-c', script], check=True, timeout=10)


def test_altered_reference_plan_is_rejected_before_following_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(doctor, 'ROOT', tmp_path)
    monkeypatch.setattr(doctor, 'verify_checkout', lambda: [])
    for name in doctor.PLANS:
        folder = tmp_path / 'plans' / name
        folder.mkdir(parents=True)
        (folder / 'plan.json').write_text('invalid')
    assert doctor.main(['--local']) == 1
    output = json.loads(capsys.readouterr().out)
    assert not output['ok'] and len(output['issues']) == 2
    assert all('plan hash mismatch' in issue for issue in output['issues'])


def test_private_artifacts_are_excluded_from_git():
    import pytest

    if not (doctor.ROOT / '.git').exists():
        pytest.skip('Git metadata unavailable in source export')
    paths = [
        'runs/test/status.json',
        'data/test.json',
        'model.safetensors',
        'optimizer.npz',
        'responses.jsonl',
        'worker.log',
        'powerwatch.sqlite3',
        '.env.local',
    ]
    ignored = subprocess.check_output(['git', 'check-ignore', '--no-index', *paths], text=True)
    assert set(ignored.splitlines()) == set(paths)
    tracked = subprocess.check_output(['git', 'ls-files', '-ci', '--exclude-standard'], text=True)
    assert not tracked.strip(), tracked


def test_integrity_report_continues_after_missing_changed_or_unreadable_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(doctor, 'ROOT', tmp_path)
    monkeypatch.setattr(doctor, 'verify_checkout', lambda: [])
    folder = tmp_path / 'plans/example'
    folder.mkdir(parents=True)
    valid = tmp_path / 'valid'
    valid.write_bytes(b'original')
    expected = doctor.digest(valid)
    (tmp_path / 'changed').write_bytes(b'new')
    (tmp_path / 'link').symlink_to(valid)
    (tmp_path / 'unreadable').touch()
    names = ['missing', 'changed', 'link', 'unreadable', 'plans', 'valid']
    plan = folder / 'plan.json'
    plan.write_text(json.dumps(dict(inputs={str(tmp_path / name): expected for name in names})))
    monkeypatch.setattr(doctor, 'PLANS', {'example': doctor.digest(plan)})
    digest = doctor.digest

    def read(path):
        assert not path.is_symlink()
        if path.name == 'unreadable':
            raise PermissionError(str(path))
        return digest(path)

    monkeypatch.setattr(doctor, 'digest', read)
    assert doctor.main(['--local']) == 1
    text = capsys.readouterr().out
    assert str(tmp_path) not in text
    output = json.loads(text)
    assert not output['ok'] and len(output['issues']) == 5
    info = output['frozen_inputs']['example']
    assert info['matched'] == 1 and info['checked'] == info['total'] == 6 and info['skipped'] == 0
    assert [r['reason'] for r in info['failures']] == [
        'missing',
        'changed',
        'symlink',
        'unreadable',
        'not_regular_file',
    ]
    assert info['failures'][1] == dict(
        file='changed',
        reason='changed',
        expected_sha256=expected,
        observed_sha256=digest(tmp_path / 'changed'),
    )
    assert doctor.frozen_inputs(False, [])['example'] == dict(
        checked=0, matched=0, skipped=6, total=6, failures=[]
    )
