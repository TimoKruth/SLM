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
