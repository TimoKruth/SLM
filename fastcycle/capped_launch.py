"""One explicit, bounded CPU launch. The operator must supply the prepared plan digest."""

import argparse
import os
import time

from screening.prepare import need

from . import study_capped as study
from .campaign import start
from .lexical_worker import safe
from .power_budget import sample
from .supervised import process_guard


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan-sha256', required=True)
    digest = parser.parse_args().plan_sha256
    budget = study.RECIPE['seconds']
    need(time.time() + budget + 5 <= study.first.END, 'Insufficient time')
    need(safe(sample(time.time()), True), 'Unsafe power')
    with process_guard():
        print(start(study, study.RUN, digest, budget))


if __name__ == '__main__':
    main()
