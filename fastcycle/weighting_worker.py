"""Train the four prespecified pooling and strength conditions."""

from . import study_weighting as study
from .paired_engine import run_study

if __name__ == '__main__':
    run_study(study, globals()['_slm_perf'])
