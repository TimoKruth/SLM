import json
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from training_dashboard.server import Handler, history, snapshot


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_resume_gap_and_rollback_preserved_with_partial_tail(tmp_path):
    p = tmp_path / 'metrics.jsonl'
    rows = [
        dict(event='start', time='2026-09-16T10:00:00+02:00', step=0, tokens=0),
        dict(event='train', time='2026-09-16T10:00:10+02:00', step=10, tokens=100, tokens_per_second=10),
        dict(event='train', time='2026-09-16T10:00:20+02:00', step=20, tokens=200, tokens_per_second=30),
        dict(event='development', time='2026-09-16T10:00:25+02:00', step=20, macro_answer_loss=1.25),
        dict(event='finished', time='2026-09-16T10:00:30+02:00'),
        dict(event='start', time='2026-09-18T10:00:00+02:00', step=10, tokens=100, resumed=True),
        dict(event='train', time='2026-09-18T10:00:10+02:00', step=15, tokens=150, tokens_per_second=15),
    ]
    p.write_text('\n'.join(json.dumps(row) for row in rows) + '\n{"event":')
    before = p.read_bytes()
    h = history(p)
    assert len(h['segments']) == 2
    assert h['segments'][0][-1]['tokens'] == 200
    assert h['segments'][0][-1]['speed'] == 20
    assert h['segments'][1][0]['tokens'] == 100
    assert h['segments'][1][-1]['tokens'] == 150  # Do not hide recovered-checkpoint rollback.
    assert len(h['development']) == 1
    assert h['sessions'][0]['end'] - h['sessions'][0]['time'] == 30
    assert h['incomplete_lines'] == 1 and p.read_bytes() == before


def test_paused_status_uses_checkpoint_instead_of_stale_running_sample(tmp_path):
    put(tmp_path / 'status.json', dict(status='paused', phase='training'))
    put(tmp_path / 'model/status.json', dict(status='running', step=109, tokens=1090, tokens_per_second=123))
    put(tmp_path / 'model/latest.json', dict(checkpoint='checkpoint-100'))
    put(tmp_path / 'model/checkpoint-100/state.json', dict(step=100, tokens=1000))
    s = snapshot(tmp_path)
    assert not s['live'] and s['recoverable']
    assert s['steps'] == 100 and s['tokens'] == 1000 and s['speed'] is None


def test_stale_heartbeat_never_claims_live_training(tmp_path, monkeypatch):
    put(
        tmp_path / 'status.json',
        dict(status='running', phase='training', pid=123, heartbeat='2020-01-01T00:00:00+00:00'),
    )
    put(tmp_path / 'model/status.json', dict(status='running', step=10, tokens=100, tokens_per_second=123))
    monkeypatch.setattr('training_dashboard.server.process_present', lambda _: True)
    s = snapshot(tmp_path)
    assert not s['live'] and s['speed'] is None and s['heartbeat_age'] > 90


def test_partial_evaluation_is_not_complete(tmp_path):
    put(tmp_path / 'PREPARATION_CHECKS.json', {'data': {'suites': {'confirmation': {'tasks': 2}}}})
    put(tmp_path / 'model/config.json', dict(data=str(tmp_path / 'data')))
    put(
        tmp_path / 'evaluations/final-confirmation/summary.json',
        dict(selected_general=2, evaluated_general=1, answer_loss=dict(examples=1), deadline_reached=False),
    )
    assert not snapshot(tmp_path)['evaluations'][1]['completed']
    put(
        tmp_path / 'evaluations/final-confirmation/summary.json',
        dict(selected_general=2, evaluated_general=2, answer_loss=dict(examples=2), deadline_reached=False),
    )
    assert snapshot(tmp_path)['evaluations'][1]['completed']


def test_http_only_serves_whitelisted_assets_and_readonly_aggregate(tmp_path):
    put(tmp_path / 'status.json', dict(status='paused', phase='training'))
    put(tmp_path / 'AUTHORIZATION.json', dict(secret='do not serve'))
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, run=tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with urlopen(base + '/api/status') as response:
            assert response.headers['Cache-Control'] == 'no-store'
            data = json.load(response)
            assert data['status'] == 'paused' and 'secret' not in data
        with urlopen(base + '/time_axis.js') as response:
            assert b'trainingElapsed' in response.read()
        for path in ['/AUTHORIZATION.json', '/../AGENTS.md']:
            with pytest.raises(HTTPError) as e:
                urlopen(base + path)
            assert e.value.code == 404
        with pytest.raises(HTTPError) as e:
            urlopen(Request(base + '/api/status', headers={'Host': 'external.example'}))
        assert e.value.code == 403
        with pytest.raises(HTTPError) as e:
            urlopen(Request(base + '/api/status', method='POST'))
        assert e.value.code == 501
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_paused_without_state_has_no_recoverable_progress(tmp_path):
    put(tmp_path / 'status.json', dict(status='paused'))
    put(tmp_path / 'model/status.json', dict(step=10, tokens=50))
    data = snapshot(tmp_path)
    assert not data['recoverable'] and data['steps'] is None and data['tokens'] is None


def test_heartbeat_in_future_does_not_claim_live_progress(tmp_path, monkeypatch):
    put(tmp_path / 'status.json', dict(status='running', pid=1, heartbeat='2099-01-01T00:00:00+00:00'))
    monkeypatch.setattr('training_dashboard.server.process_present', lambda _: True)
    assert not snapshot(tmp_path)['live']


def test_history_reuses_unchanged_files_and_recovers_partial_writes(tmp_path, monkeypatch):
    path = tmp_path / 'metrics.jsonl'
    path.write_bytes(b'null\n{"name":"\xc3')
    first = history(path)
    assert first['incomplete_lines'] == 2
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', lambda *_: pytest.fail('must not reread unchanged metrics'))
        assert history(path) == first
    with path.open('ab') as stream:
        stream.write(b'\xa9"}\n')
    assert history(path)['incomplete_lines'] == 1
    path.write_text('')
    assert history(path)['incomplete_lines'] == 0


def test_summary_without_selected_count_never_claims_full_coverage(tmp_path):
    put(
        tmp_path / 'evaluations/final-dev/summary.json',
        dict(evaluated_general=5, answer_loss=dict(examples=5)),
    )
    assert not snapshot(tmp_path)['evaluations'][0]['completed']


def test_http_rejects_cross_origin_and_handles_malformed_snapshots(tmp_path):
    put(tmp_path / 'status.json', [])
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, run=tmp_path)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}/api/status'
        try:
            for headers in [{'Host': 'localhost:unrelated'}, {'Sec-Fetch-Site': 'cross-site'}]:
                with pytest.raises(HTTPError) as error:
                    urlopen(Request(url, headers=headers), timeout=3)
                assert error.value.code == 403
            with pytest.raises(HTTPError) as error:
                urlopen(url, timeout=3)
            assert error.value.code == 503
            assert error.value.headers['Cross-Origin-Resource-Policy'] == 'same-origin'
            assert str(tmp_path) not in error.value.read().decode()
        finally:
            server.shutdown()
            thread.join()


def test_completed_subset_is_not_a_completed_suite(tmp_path):
    put(tmp_path / 'PREPARATION_CHECKS.json', {'data': {'suites': {'dev': {'tasks': 20}}}})
    put(
        tmp_path / 'evaluations/final-dev/summary.json',
        dict(selected_general=3, evaluated_general=3, answer_loss=dict(examples=3)),
    )
    assert not snapshot(tmp_path)['evaluations'][0]['completed']
