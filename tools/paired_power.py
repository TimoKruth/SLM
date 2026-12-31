"""Plan a paired comparison on independent groups. No questions or scores are read."""

import argparse
import math
from functools import lru_cache


@lru_cache(maxsize=1)
def critical_losses(n):
    """Largest loss count giving a positive two-sided exact McNemar result at 5%.

    For d discordant groups, the numerator of the left tail through k is
    S(d,k) = sum(comb(d,i) for i in range(k+1)). The denominator is 2**d.
    Pascal's rule gives S(d+1,k) = 2 S(d,k) - comb(d,k). The critical k can
    increase by at most one as d increases. Keep the comparison integral.
    """
    k, cumulative, boundary = -1, 0, 0
    result = [k]
    for d in range(1, n + 1):
        cumulative = 2 * cumulative - boundary
        # The candidate next boundary is comb(d,k+1).
        candidate = 1 if k < 0 else boundary * d // (k + 1)
        if 40 * (cumulative + candidate) <= (1 << d):
            k += 1
            cumulative += candidate
            boundary = candidate
        elif k >= 0:
            boundary = boundary * d // (d - k)
        result.append(k)
    return tuple(result)


def probability(n, k, p):
    if p == 0 or p == 1:
        return float(k == n * p)
    return math.exp(
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def power(groups, discordance, gain):
    """Probability of detecting a positive gain. Rates are fractions of all groups."""
    if type(groups) is not int or not 1 <= groups <= 10000 or not 0 <= gain <= discordance <= 1:
        raise ValueError('Expected 1–10000 groups and 0 <= gain <= discordance <= 1')
    if not discordance:
        return 0.0
    loss = (discordance - gain) / (2 * discordance)

    def contribution(d, k):
        if k < 0:
            return 0.0
        weight = probability(groups, d, discordance)
        if not weight:
            return 0.0
        # Sum the smaller tail from its boundary towards its extreme.
        reflected = k >= d * loss
        if reflected:
            k = d - k - 1
        p = 1 - loss if reflected else loss
        term = total = probability(d, k, p)
        while k and term > 0:
            term *= k * (1 - p) / ((d - k + 1) * p)
            total += term
            k -= 1
        return weight * (1 - total if reflected else total)

    return min(1.0, max(0.0, math.fsum(contribution(d, k) for d, k in enumerate(critical_losses(groups)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', type=int, required=True)
    parser.add_argument(
        '--discordance-pct', type=float, required=True, help='Percent solved by exactly one method'
    )
    parser.add_argument('--gain-pp', type=float, required=True, help='Assumed gain in percentage points')
    args = parser.parse_args()
    try:
        value = power(args.groups, args.discordance_pct / 100, args.gain_pp / 100)
    except ValueError as exc:
        parser.error(str(exc))
    print(f'Probability of a significant positive result under the stated assumptions: {value:.2%}')


if __name__ == '__main__':
    main()
