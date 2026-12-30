"""One-shot binding study admission. No implicit start or delayed retry."""

import argparse
import time

from benchmark_eval.prepare import ROOT
from screening.prepare import need

from . import study_binding as study
from .campaign import start
from .power_budget import action, sample
from .supervised import process_guard

RUN = ROOT / 'runs/binding-2026-12-30'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plan-sha256', required=True)
    opt = parser.parse_args()
    budget = study.RECIPE['seconds']
    need(time.time() + budget + 5 <= study.END, 'Insufficient time before absolute cutoff')
    need(action(sample(time.time()), starting=True) == 'run', 'No power headroom')
    with process_guard():
        print(start(study, RUN, opt.plan_sha256, budget))


if __name__ == '__main__':
    main()
