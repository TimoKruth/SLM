"""Use only explicit exact calculations, with bounded decimal operands and no code evaluation."""

import re
from fractions import Fraction

from benchmark_eval.tasks import extract

NUMBER = r'-?\d{1,9}(?:\.\d{1,6})?'
BINARY = re.compile(rf'({NUMBER})([+*/-])({NUMBER})=({NUMBER})')


def checked(line):
    m = BINARY.fullmatch(line)
    if not m:
        return False
    x, y, z = (Fraction(m[i]) for i in (1, 3, 4))
    if m[2] == '/':
        return bool(y) and x == y * z
    return {'+': x + y, '-': x - y, '*': x * y}[m[2]] == z


def trace(answer):
    body, sep, final = answer.partition('####')
    steps = re.findall(r'<<([^<>]+)>>', body)
    if not sep or not steps or len(steps) != body.count('<<'):
        return None
    text = '\n'.join(steps) + '\nFinal answer: ' + final.strip()
    return text if verified(text) else None


def verified(text):
    final = extract(text)
    steps = text.strip().splitlines()[:-1]
    return bool(
        steps
        and len(steps) <= 12
        and final
        and re.fullmatch(NUMBER, final)
        and all(checked(s) for s in steps)
        and Fraction(steps[-1].split('=')[1]) == Fraction(final)
    )
