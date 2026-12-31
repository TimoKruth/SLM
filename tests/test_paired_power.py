import math

import pytest

from tools.paired_power import critical_losses, power


def direct(n, discordance, gain):
    """Independently enumerate each possible win/loss/tie count."""
    win = (discordance + gain) / 2
    loss = (discordance - gain) / 2
    tie = 1 - discordance
    value = 0
    for d in range(n + 1):
        mass = 0
        for losses in range(d + 1):
            mass += math.comb(d, losses)
            if 40 * mass > 2**d:
                break
            value += (
                math.comb(n, d) * math.comb(d, losses) * win ** (d - losses) * loss**losses * tie ** (n - d)
            )
    return value


@pytest.mark.parametrize(
    'rate,gain', [(0, 0), (0.07, 0), (0.07, 0.02), (0.13, 0.13), (0.65, 0.04), (1, 0.2), (1, 1)]
)
def test_against_multinomial_enumeration(rate, gain):
    for n in (1, 5, 6, 25, 100, 253):
        assert power(n, rate, gain) == pytest.approx(direct(n, rate, gain), abs=1e-11)


def test_integral_boundary_including_first_rejection():
    assert critical_losses(6) == (-1, -1, -1, -1, -1, -1, 0)
    for n, k in enumerate(critical_losses(250)):
        mass = sum(math.comb(n, i) for i in range(k + 1))
        assert 40 * mass <= 2**n < 40 * (mass + math.comb(n, k + 1))
    assert critical_losses(63)[63] == 23


@pytest.mark.parametrize(
    'args',
    [
        (0, 0.1, 0.01),
        (True, 0.1, 0.01),
        (10001, 0.1, 0.01),
        (10, 0.02, 0.03),
        (10, 0.2, -0.01),
        (10, 1.1, 0.1),
        (10, 0.2, float('nan')),
    ],
)
def test_bad_plan(args):
    with pytest.raises(ValueError):
        power(*args)


def test_reported_planning_scenarios():
    for n, rate, percent in [
        (923, 0.07, 59.35),
        (923, 0.15, 31.82),
        (2000, 0.07, 91.50),
        (2000, 0.15, 61.66),
        (4000, 0.15, 89.84),
    ]:
        assert round(100 * power(n, rate, 0.02), 2) == percent
