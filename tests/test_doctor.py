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


def provision_runtime(root, monkeypatch):
    import plistlib
    from types import SimpleNamespace

    root = root.resolve()
    exe = root / 'app/Contents/Resources/ollama'
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b'december')
    exe.chmod(0o700)
    (exe.parents[1] / 'Info.plist').write_bytes(plistlib.dumps({'CFBundleShortVersionString': '0.40.26'}))
    refs = {}
    for name in ('qwen38', 'qwen4'):
        p = root / 'runs/replication-gap-2026-12-30' / name / 'plan.json'
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps(dict(name=name, inputs={str(exe): doctor.digest(exe)})))
        refs[name] = doctor.digest(p)
    panel = root / 'reports/gap-2026-12-30/panel.json'
    panel.parent.mkdir(parents=True)
    panel.write_text(json.dumps(dict(references={k: dict(plan=h) for k, h in refs.items()})))
    legacy = 'qwen-reference-2026-09-16'
    frozen = root / 'plans' / legacy / 'plan.json'
    frozen.parent.mkdir(parents=True)
    other = root / 'private/ollama'
    other.parent.mkdir()
    other.write_bytes(b'old')
    frozen.write_text(
        json.dumps(dict(inputs={str(exe): doctor.digest(other), str(other): doctor.digest(other)}))
    )
    monkeypatch.setattr(doctor, 'ROOT', root)
    monkeypatch.setattr(doctor, 'OLLAMA', exe)
    monkeypatch.setattr(doctor, 'REFERENCE_PLANS', refs)
    monkeypatch.setattr(doctor, 'PLANS', {legacy: doctor.digest(frozen)})
    monkeypatch.setattr(doctor, 'verify_checkout', lambda: [])

    def verify(command, **kwargs):
        assert command == ['/usr/bin/codesign', '--verify', '--strict', '-R=' + doctor.SIGNER, str(exe)]
        assert kwargs['timeout'] == 15
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(doctor.subprocess, 'run', verify)
    return exe, other


def test_separate_current_and_historical_ollama_checks(tmp_path, monkeypatch, capsys):
    exe, other = provision_runtime(tmp_path, monkeypatch)
    assert doctor.main(['--local']) == 1
    assert not json.loads(capsys.readouterr().out)['historical_inputs_exact']
    assert doctor.main(['--local', '--current-ollama']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['ok'] and data['ollama']['sha256'] == doctor.digest(exe)
    assert data['historical_inputs_exact'] is False
    old = data['frozen_inputs']['qwen-reference-2026-09-16']
    assert old['matched'] == 1 and old['total'] == 2 and old['failures'][0]['verified_against']
    # The same basename and same new digest elsewhere must still fail.
    other.write_bytes(exe.read_bytes())
    assert doctor.main(['--local', '--current-ollama']) == 1
    assert len(json.loads(capsys.readouterr().out)['issues']) == 1


def test_new_or_nonexecutable_ollama_cannot_pass(tmp_path, monkeypatch, capsys):
    exe, _ = provision_runtime(tmp_path, monkeypatch)
    for reason in ('permissions', 'changed', 'symlink', 'missing'):
        if reason == 'permissions':
            exe.chmod(0o600)
        elif reason == 'changed':
            exe.chmod(0o700)
            exe.write_bytes(b'unapproved')
        elif reason == 'symlink':
            real = exe.with_suffix('.real')
            exe.rename(real)
            real.write_bytes(b'december')
            exe.symlink_to(real)
        else:
            exe.unlink()
        assert doctor.main(['--local', '--current-ollama']) == 1
        data = json.loads(capsys.readouterr().out)
        assert not data['ok'] and 'ollama' not in data and len(data['issues']) == 2


def test_both_current_plans_must_be_verified(tmp_path, monkeypatch, capsys):
    provision_runtime(tmp_path, monkeypatch)
    for name in doctor.REFERENCE_PLANS:
        p = tmp_path / 'runs/replication-gap-2026-12-30' / name / 'plan.json'
        raw = p.read_bytes()
        p.write_text('{}')
        assert doctor.main(['--current-ollama']) == 1
        assert 'plan hash mismatch' in json.loads(capsys.readouterr().out)['issues'][0]
        p.write_bytes(raw)


def test_cli_signature_and_version_must_match(tmp_path, monkeypatch, capsys):
    import plistlib
    from types import SimpleNamespace

    exe, _ = provision_runtime(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(doctor.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=1))
        assert doctor.main(['--current-ollama']) == 1
        assert 'signature' in json.loads(capsys.readouterr().out)['issues'][0]
    (exe.parents[1] / 'Info.plist').write_bytes(plistlib.dumps(dict(CFBundleShortVersionString='new')))
    assert doctor.main(['--current-ollama']) == 1
    assert 'version' in json.loads(capsys.readouterr().out)['issues'][0]


def test_broken_metadata_and_link_loops_still_report_json(tmp_path, monkeypatch, capsys):
    exe, _ = provision_runtime(tmp_path, monkeypatch)
    info = exe.parents[1] / 'Info.plist'
    for broken in (b'<?xml version="1.0"?><plist><dict>', b'<?xml version="1.0" encoding="bogus"?><plist/>'):
        info.write_bytes(broken)
        assert doctor.main(['--current-ollama']) == 1
        assert 'metadata' in json.loads(capsys.readouterr().out)['issues'][0]
    exe.unlink()
    exe.symlink_to(exe)
    assert doctor.main(['--current-ollama']) == 1
    assert 'inaccessible' in json.loads(capsys.readouterr().out)['issues'][0]
