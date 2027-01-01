"""Read questions alone to protect all three external panels from further use."""

from benchmark_eval.prepare import ROOT
from benchmark_eval.storage import sha
from screening.prepare import need
from tools.screen_report import read

from . import retired_external

REQUESTS = ROOT / 'runs/matched-2027-01-01/requests.json'
DIGEST = '1375f7cc2feb0d5d94be1b1f1d307321b3d27c6658886ef0841c01940d3eeb7b'


def exclusions():
    need(REQUESTS.resolve() == REQUESTS and sha(REQUESTS) == DIGEST, 'Changed matched request file')
    return retired_external.extend(retired_external.exclusions(), read(REQUESTS), 1468)


if __name__ == '__main__':
    print(
        f'Checked 768 + 923 + 1,468 external questions, excluding {len(exclusions())} distinct 12-word sequences.'
    )
