"""Single monitored CPU campaign with a hard cutoff and charge reserve."""

import argparse
import os
import time

from screening.prepare import need

from . import study_interaction as study
from .campaign import start
from .cpu_reserve import action, sample
from .supervised import process_guard


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan-sha256', required=True)
    digest = parser.parse_args().plan_sha256
    budget = study.RECIPE['seconds']
    need(time.time() + budget + 5 <= study.END, 'Insufficient time')
    need(action(sample(time.time()), True) == 'run', 'No CPU charge reserve')
    with process_guard():
        print(start(study, study.RUN, digest, budget))


if __name__ == '__main__':
    main()
