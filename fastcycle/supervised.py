"""Rescan once on a transient macOS process-list failure. Never retry a campaign."""

import sys
from contextlib import contextmanager

from . import admission, campaign


def inspect_jobs(scan):
    try:
        return scan()
    except SystemError as error:
        if 'proc_cmdline' not in str(error) or not isinstance(
            error.__cause__ or error.__context__, PermissionError
        ):
            raise
        print(
            'Transient macOS process-list error. Rechecking the full process list.',
            file=sys.stderr,
            flush=True,
        )
        return scan()


@contextmanager
def process_guard():
    scan = admission.active_jobs

    def inspect():
        return inspect_jobs(scan)

    admission.active_jobs = inspect
    try:
        yield
    finally:
        admission.active_jobs = scan


def main():
    with process_guard():
        campaign.main()


if __name__ == '__main__':
    main()
