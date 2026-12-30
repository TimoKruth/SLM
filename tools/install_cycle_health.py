"""Install or remove the per-user, low-I/O-priority SLM telemetry reader on macOS."""

import argparse
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

LABEL = 'com.local.slm.cycle-health'
ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home() / 'Library/Application Support/SLM-Cycle-Health'
PLIST = Path.home() / 'Library/LaunchAgents' / (LABEL + '.plist')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remove', action='store_true')
    opt = parser.parse_args()
    domain = f'gui/{os.getuid()}'
    name = domain + '/' + LABEL
    files = [
        ROOT / 'fastcycle/power_budget.py',
        ROOT / 'tools/cycle_health.py',
        ROOT / '.agents/skills/read-training-status/scripts/status.py',
    ]
    if PLIST.exists():
        existing = plistlib.loads(PLIST.read_bytes())
        if existing.get('Label') != LABEL or str(HOME / 'cycle_health.py') not in existing.get(
            'ProgramArguments', []
        ):
            raise RuntimeError('Unrelated agent at destination')
    if not opt.remove:
        HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        for src in files:
            tmp = HOME / (src.name + '.tmp')
            shutil.copyfile(src, tmp)
            tmp.chmod(0o600)
            tmp.replace(HOME / src.name)
        command = [
            str(Path(sys.executable).resolve()),
            '-I',
            '-B',
            str(HOME / 'cycle_health.py'),
            '--reader',
            str(HOME / 'status.py'),
            '--project',
            str(ROOT),
            '--save',
        ]
        subprocess.run(command, check=True)
    if subprocess.run(['launchctl', 'print', name], capture_output=True).returncode == 0:
        subprocess.run(['launchctl', 'bootout', name], check=True)
    if opt.remove:
        PLIST.unlink(missing_ok=True)
        for src in files:
            (HOME / src.name).unlink(missing_ok=True)
        return
    config = dict(
        Label=LABEL,
        ProgramArguments=command,
        RunAtLoad=True,
        StartInterval=60,
        LowPriorityIO=True,
        # Background QoS can defer the reader by several minutes during training.
        ProcessType='Standard',
    )
    PLIST.write_bytes(plistlib.dumps(config))
    PLIST.chmod(0o600)
    subprocess.run(['launchctl', 'bootstrap', domain, str(PLIST)], check=True)


if __name__ == '__main__':
    main()
