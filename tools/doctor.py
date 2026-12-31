"""Read-only integrity check for a clean checkout or the original campaign workstation."""

import argparse
import hashlib
import json
import os
import platform
import plistlib
import stat
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from xml.parsers.expat import ExpatError

from packaging.markers import Marker

from slm.artifacts import load_tokenizer, resolve_model, validate_weights

ROOT = Path(__file__).resolve().parents[1]
PLANS = {
    'fresh47-2026-09-16': '6b963b91190e9c7b691b60304d5994b46d5465f27c2c4e00c49ab1e4139c8740',
    'qwen-reference-2026-09-16': '857c654f0b41069c87527e8b0179650e83e5c8ab555ce294eb308bcac5e87659',
}
OLLAMA = Path('/Applications/Ollama.app/Contents/Resources/ollama')
REFERENCE_PLANS = {
    'qwen38': '2bc25d5a7846c2b0cd31d5ce1cf6e80030f6be0a7e832c638bab71ae3490e50f',
    'qwen4': '60a6c0cb9d6ee8f62298a3e20db5ee5357931d5f3efb1675a4cbdaf9e7a93de1',
}
SIGNER = (
    'anchor apple generic and identifier "ai.ollama.ollama" and certificate leaf[subject.OU] = "3MU9H2V9Y9"'
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def mismatch(path, expected):
    """Keep local paths private and distinguish missing evidence from changed bytes."""
    try:
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            return dict(reason='symlink')
        if not stat.S_ISREG(mode):
            return dict(reason='not_regular_file')
        actual = digest(path)
    except FileNotFoundError:
        return dict(reason='missing')
    except OSError:
        return dict(reason='unreadable')
    if actual != expected:
        return dict(reason='changed', expected_sha256=expected, observed_sha256=actual)
    return None


def current_ollama():
    """Verify the installed CLI against both completed December references, without executing it."""
    report = json.loads((ROOT / 'reports/gap-2026-12-30/panel.json').read_bytes())
    hashes = set()
    for model, expected in REFERENCE_PLANS.items():
        path = ROOT / 'runs/replication-gap-2026-12-30' / model / 'plan.json'
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'{model} December plan missing or linked')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected or report['references'][model]['plan'] != expected:
            raise ValueError(f'{model} December plan hash mismatch')
        hashes.add(json.loads(raw)['inputs'][str(OLLAMA)])
    if len(hashes) != 1:
        raise ValueError('December reference plans disagree on Ollama')
    expected = hashes.pop()
    try:
        resolved = OLLAMA.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError('Ollama executable missing or inaccessible') from exc
    if resolved != OLLAMA or not os.access(OLLAMA, os.X_OK):
        raise ValueError('Ollama executable missing, linked or not executable')
    if detail := mismatch(OLLAMA, expected):
        raise ValueError(f'Ollama {detail["reason"]} relative to both December reference plans')
    try:
        result = subprocess.run(
            ['/usr/bin/codesign', '--verify', '--strict', '-R=' + SIGNER, str(OLLAMA)],
            capture_output=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError('Could not verify the Ollama signature') from exc
    if result.returncode:
        raise ValueError('Ollama signature or signing identity mismatch')
    try:
        info = plistlib.loads((OLLAMA.parents[1] / 'Info.plist').read_bytes())
    except (OSError, ExpatError, LookupError, ValueError) as exc:
        raise ValueError('Unreadable Ollama bundle metadata') from exc
    if not isinstance(info, dict) or info.get('CFBundleShortVersionString') != '0.40.26':
        raise ValueError('Unexpected Ollama bundle version for the December executable')
    return dict(version='0.40.26', sha256=expected, signature_verified=True, plans=REFERENCE_PLANS)


def frozen_inputs(local, issues, *, runtime=None):
    counts = {}
    for name, expected in PLANS.items():
        path = ROOT / 'plans' / name / 'plan.json'
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            issues.append(f'{name} plan hash mismatch')
            continue
        plan = json.loads(content)
        original = Path(plan['data']).parent.parent if 'data' in plan else None
        checked = 0
        failures = []
        for filename, pinned in plan['inputs'].items():
            file = Path(filename)
            if not local:
                # The separate Qwen worktree and private corpus are absent in CI.
                if (
                    original is None
                    or not file.is_relative_to(original)
                    or file.is_relative_to(original / 'data')
                ):
                    continue
                file = ROOT / file.relative_to(original)
            checked += 1
            if detail := mismatch(file, pinned):
                failures.append(dict(file=file.name, **detail))
                if (
                    local
                    and runtime is not None
                    and name == 'qwen-reference-2026-09-16'
                    and file == OLLAMA
                    and detail['reason'] == 'changed'
                    and detail['observed_sha256'] == runtime['sha256']
                ):
                    failures[-1]['verified_against'] = 'December 30 Qwen plans'
                    continue
                issues.append(f'{name} {detail["reason"]} input: {file.name}')
        counts[name] = dict(
            checked=checked,
            matched=checked - len(failures),
            skipped=len(plan['inputs']) - checked,
            total=len(plan['inputs']),
            failures=failures,
        )
    return counts


def verify_checkout():
    issues = []
    if sys.version_info[:2] != (3, 12):
        issues.append('Use Python 3.12')
    if (platform.system(), platform.machine()) != ('Darwin', 'arm64'):
        issues.append('The supported runtime requires Apple Silicon macOS')
    lock = tomllib.loads((ROOT / 'uv.lock').read_text())
    root = next(p for p in lock['package'] if p['name'] == 'benchmark-slm')
    packages = {p['name']: p for p in lock['package']}
    pending = root['dependencies'] + root['dev-dependencies']['dev']
    seen = set()
    while pending:
        edge = pending.pop()
        if 'marker' in edge and not Marker(edge['marker']).evaluate():
            continue
        package = packages[edge['name']]
        if package['name'] in seen:
            continue
        name = package['name']
        seen.add(name)
        pending.extend(package.get('dependencies', []))
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = 'missing'
        if actual != package['version']:
            issues.append(f'{name} expected {package["version"]}, found {actual}')
    if json.loads((ROOT / 'run_defaults.json').read_text()).get('monitoring') != 'light':
        issues.append('Expected light monitoring')
    return issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--local',
        action='store_true',
        help='Verify every original path, including private data and the Qwen worktree',
    )
    parser.add_argument(
        '--model', type=Path, help='Also validate the latest numbered local checkpoint and tokenizer'
    )
    parser.add_argument(
        '--current-ollama',
        action='store_true',
        help='Verify signed Ollama against both December 30 plans and report September drift separately',
    )
    args = parser.parse_args(argv)
    result = dict(local=args.local, runtime_admission_checked=False, inference_started=False)
    issues = []
    try:
        issues.extend(verify_checkout())
        if args.current_ollama:
            try:
                result['ollama'] = current_ollama()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f'Current Ollama check failed: {exc}')
        inputs = frozen_inputs(args.local, issues, runtime=result.get('ollama'))
        result['frozen_inputs'] = inputs
        if args.local:
            result['historical_inputs_exact'] = len(inputs) == len(PLANS) and all(
                row['matched'] == row['total'] for row in inputs.values()
            )
        if args.model:
            files = resolve_model(args.model)
            result['model'] = dict(
                checkpoint=files.weights.parent.name,
                parameters=validate_weights(files),
                vocabulary=load_tokenizer(files).get_vocab_size(),
                context=files.config['context'],
                weights_sha256=digest(files.weights),
            )
            if files.directory == (ROOT / 'runs/fresh47-97m-2026-09-16/model').resolve():
                baseline = json.loads((ROOT / 'reports/fresh47-2026-09-18/aggregate.json').read_text())
                plan = json.loads((ROOT / 'plans/fresh47-2026-09-16/plan.json').read_text())
                if (
                    files.weights.parent.name != baseline['checkpoint']
                    or result['model']['weights_sha256'] != baseline['checkpoint_sha256']
                    or files.config != plan['model']
                    or digest(files.tokenizer) != plan['inputs'][plan['data'] + '/tokenizer.json']
                ):
                    issues.append('Fresh47 checkpoint, architecture or tokenizer differs from the baseline')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        issues.append(str(exc))
    print(json.dumps(dict(**result, ok=not issues, issues=issues), indent=2))
    return int(bool(issues))


if __name__ == '__main__':
    raise SystemExit(main())
