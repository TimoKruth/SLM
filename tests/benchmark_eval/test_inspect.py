import json
import subprocess
import sys

import pytest

from benchmark_eval.inspect import inspect_plan, main
from benchmark_eval.prepare import sha
from benchmark_eval.settings import Settings
from benchmark_eval.tasks import extract, load_tasks, validate_task


def snapshot(tmp_path):
    suite = tmp_path / 'suite.json'
    suite.write_text(json.dumps([dict(id='1', source='toy', kind='text', prompt='Say yes', reference='yes')]))
    plan = dict(settings=Settings(backend='slm', context_tokens=1024).to_dict(),
                inputs={str(suite): sha(suite)}, suite=str(suite), tasks=1)
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    return suite


def test_inspection_is_read_only_and_reports_stale_inputs(tmp_path):
    suite = snapshot(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = inspect_plan(tmp_path)
    assert result['checked_inputs_valid'] and result['unused']
    assert not result['runtime_admission_checked'] and not result['inference_started']
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    suite.write_text('[]')
    result = inspect_plan(tmp_path)
    assert not result['checked_inputs_valid']
    assert {v['issue'] for v in result['issues']} == {'hash_mismatch', 'invalid_suite'}


def test_inspection_distinguishes_unchecked_blobs_and_run_markers(tmp_path):
    snapshot(tmp_path)
    path = tmp_path / 'plan.json'
    plan = json.loads(path.read_text())
    plan['model_blobs'] = {str(tmp_path / 'missing-blob'): '0' * 64}
    path.write_text(json.dumps(plan))
    result = inspect_plan(tmp_path)
    assert result['checked_inputs_valid'] and result['model_blobs_unchecked'] == 1
    result = inspect_plan(tmp_path, verify_model_blobs=True)
    assert not result['checked_inputs_valid'] and result['model_blobs_unchecked'] == 0
    assert result['issues'][0]['issue'] == 'unreadable'
    (tmp_path / 'AUTHORIZATION.json').write_text('{}')
    result = inspect_plan(tmp_path)
    assert not result['unused'] and result['run_markers'] == ['AUTHORIZATION.json']


def test_inspection_cli_exit_codes(tmp_path, capsys):
    snapshot(tmp_path)
    assert main(['--run', str(tmp_path)]) == 0
    assert main(['--run', str(tmp_path), '--plan-sha256', 'incorrect']) == 1
    assert 'plan_hash_mismatch' in capsys.readouterr().out
    (tmp_path / 'plan.json').write_text('broken JSON')
    assert main(['--run', str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)['inference_started'] is False


def test_inspection_does_not_import_device_code(tmp_path):
    snapshot(tmp_path)
    script = '''
import sys
from benchmark_eval.inspect import inspect_plan
assert inspect_plan(sys.argv[1])['checked_inputs_valid']
assert not any(name == 'mlx' or name.startswith('mlx.') for name in sys.modules)
'''
    subprocess.run([sys.executable, '-c', script, str(tmp_path)], check=True, timeout=10)


@pytest.mark.parametrize('value', [None, {}, [None], ['task'], {'general': 'invalid'}])
def test_invalid_suite_shapes_fail_before_preparation(tmp_path, value):
    suite = tmp_path / 'suite.json'
    suite.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='list of task objects'):
        load_tasks(suite)


@pytest.mark.parametrize('field', ['requires_tools', 'requires_images'])
def test_legacy_import_preserves_unsupported_modality_flags(tmp_path, field):
    suite = tmp_path / 'suite.json'
    suite.write_text(json.dumps([dict(original_id='1', source='toy', prompt='Question', answer='yes', **{field: True})]))
    with pytest.raises(ValueError, match='text-only'):
        load_tasks(suite)


def test_legacy_record_cannot_grade_against_a_different_reference():
    with pytest.raises(ValueError, match='Legacy grader record'):
        validate_task(dict(id='1', source='toy', kind='legacy_proxy', prompt='Say yes', reference='yes',
                           legacy=dict(source='toy', prompt='Say yes', answer='no')))


@pytest.mark.parametrize('text', ['Final answer:B', 'FINAL ANSWER:   B', 'Reasoning\nFinal answer:\tB'])
def test_final_marker_allows_horizontal_whitespace(text):
    assert extract(text) == 'B'


@pytest.mark.parametrize('temperature', [None, '0', True, [], float('inf')])
def test_temperature_type_errors_are_actionable(temperature):
    with pytest.raises(ValueError, match='temperature'):
        Settings(backend='slm', context_tokens=1024, temperature=temperature)
