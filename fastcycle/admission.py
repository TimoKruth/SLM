"""Local SLM admission. An active cloud client must not lose its Ollama connection."""

import http.client
import json
import sqlite3
import subprocess
import time
from pathlib import Path

import psutil

from screening.prepare import need
from slm_perf.__main__ import active_jobs


def idle_server(process):
    need(process.exe() == '/Applications/Ollama.app/Contents/Resources/ollama', 'Unknown Ollama binary')
    listeners = [s.laddr for s in process.net_connections('tcp') if s.status == 'LISTEN']
    need(
        listeners == [('127.0.0.1', 11434)] and not process.children(), 'Unexpected Ollama listener or runner'
    )
    client = http.client.HTTPConnection('127.0.0.1', 11434, timeout=2)
    try:
        client.request('GET', '/api/ps')
        response = client.getresponse()
        need(
            response.status == 200 and json.loads(response.read())['models'] == [],
            'Ollama has resident models',
        )
    finally:
        client.close()


def admission():
    need(
        'AC Power' in subprocess.check_output(['pmset', '-g', 'batt'], text=True, timeout=3), 'Mains required'
    )
    db = Path.home() / 'Library/Application Support/PowerWatch/data/powerwatch.sqlite3'
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True, timeout=1) as conn:
        conn.execute('PRAGMA query_only=ON')
        row = conn.execute(
            'SELECT ts,power_source,thermal_state FROM samples ORDER BY ts DESC LIMIT 1'
        ).fetchone()
    need(
        row and -5 <= time.time() - row[0] <= 90 and row[1] == 'AC Power',
        'Fresh AC PowerWatch sample required',
    )
    need(row[2] not in ('serious', 'critical'), 'Thermal pressure')
    need(not active_jobs(), 'Competing GPU job')
    need(psutil.virtual_memory().available >= 6 * 2**30, 'Low available memory')
    servers = []
    for p in psutil.process_iter(['name']):
        if 'ollama' not in (p.info['name'] or '').lower():
            continue
        try:
            args = p.cmdline()
            need('runner' not in args, 'Ollama runner active')
            if 'serve' in args:
                servers.append(p)
        except psutil.NoSuchProcess:
            continue
    need(len(servers) <= 1, 'Multiple Ollama servers')
    for server in servers:
        idle_server(server)
    return len(servers)


def check(run, auth):
    need(time.time() < auth['deadline'] and time.monotonic() < auth['end_monotonic'], 'Hard deadline')
    need(not (run / 'STOP').exists(), 'STOP requested')
    admission()
