"""Train the two matched similar-distractor conditions."""

from . import study_neighbors as study
from .paired_engine import run_study

if __name__ == '__main__':
    run_study(study, globals()['_slm_perf'])
