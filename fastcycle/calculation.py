"""Conservative solvers for two-column tables and explicitly dimensioned polygons."""

import math
import operator
import re
from collections import Counter
from decimal import Decimal
from statistics import median


def number(value):
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def table(text):
    if '\nTable:\n' not in text or '\n\nQuestion: ' not in text:
        return None
    data, _, tail = text.split('\nTable:\n', 1)[1].partition('\n\nQuestion: ')
    lines = tail.splitlines()
    if not lines or len(data) > 10000:
        return None
    query = lines[0].lower().split('. ')[-1]
    rows = [[c.strip() for c in r.split('|')] for r in data.splitlines()]
    if len(rows) < 2 or any(len(row) != 2 for row in rows):
        return None
    freq = rows[0][1].casefold() == 'frequency'
    pattern = r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
    if not re.fullmatch(pattern, rows[0][1]):
        rows = rows[1:]
    if not rows or any(not re.fullmatch(pattern, r[1]) for r in rows):
        return None
    values = [Decimal(v.replace(',', '')) for _, v in rows]
    if freq:
        if any(n < 0 or int(n) != n for n in values) or sum(values) > 10000:
            return None
        if re.search(r'\b(in all|in total|altogether|sample size)\b', query) and not re.search(
            r'\d|more than|less than|at least|at most', query
        ):
            return str(sum(map(int, values)))
        if not all(re.fullmatch(pattern, k) for k, _ in rows):
            return None
        keys = [Decimal(k.replace(',', '')) for k, _ in rows]
        comparisons = {
            'more than': operator.gt,
            'greater than': operator.gt,
            'above': operator.gt,
            'fewer than': operator.lt,
            'less than': operator.lt,
            'below': operator.lt,
            'at least': operator.ge,
            'at most': operator.le,
            'exactly': operator.eq,
        }
        m = re.search(r'\b(' + '|'.join(comparisons) + r') (' + pattern + r')\b', query)
        if m and 'how many' in query and len(re.findall(pattern, query)) == 1:
            val = Decimal(m[2].replace(',', ''))
            return str(sum(int(n) for k, n in zip(keys, values, strict=True) if comparisons[m[1]](k, val)))
        values = [k for k, n in zip(keys, values, strict=True) for _ in range(int(n))]
    if not values:
        return None
    terms = re.findall(r'\b(range|mode|median|mean|average|total|in all|altogether|minimum|maximum)\b', query)
    if len(terms) != 1 or re.search(
        r'\b(except|excluding|without|if|between|probability|round|per|more than|less than)\b', query
    ):
        return None
    key = terms[0]
    if key == 'mode':
        popular = Counter(values).most_common(2)
        if len(popular) > 1 and popular[0][1] == popular[1][1]:
            return None
        value = popular[0][0]
    elif key in ('mean', 'average'):
        value = sum(values) / len(values)
        if value.as_tuple().exponent < -6:
            return None
    elif key == 'median':
        value = median(values)
    elif key == 'range':
        value = max(values) - min(values)
    elif key in ('maximum', 'minimum'):
        value = (max if key == 'maximum' else min)(values)
    elif not freq and not re.search(r'\d', query):
        indices = [
            i
            for i, (label, _) in enumerate(rows)
            if label and re.search(r'(?<!\w)' + re.escape(label.casefold()) + r'(?!\w)', query)
        ]
        if len(indices) == 1 or ' and ' in query and not indices:
            return None
        value = sum(values[i] for i in indices) if indices else sum(values)
    else:
        return None
    unit = next((x[6:].strip() for x in lines if x.startswith('Unit: ')), '')
    return (number(value) + ' ' + unit).strip()


def perimeter(text):
    """Infer an integral perimeter from complete sides or explicit perpendicular constraints."""
    if 'perimeter' not in text.lower() or '[asy]' in text or len(text) > 4000:
        return None
    clean = re.sub(r'\\(?:overline|mathrm|text)\{([A-Z]+)\}', r'\1', text).replace('$', '')
    if not re.search(r'(?i:\b(?:find|what is|calculate|determine|compute) (?:the )?perimeter\b)', clean):
        return None
    if len(set(re.findall(r'\b[A-Z]{3,8}\b', clean))) > 1:
        return None
    match = re.search(
        r'(?i:\b(?:triangle|quadrilateral|polygon|rectangle|square|trapezoid|pentagon|hexagon|perimeter of))\s+([A-Z]{3,8})\b',
        clean,
    )
    if not match:
        return None
    vertices = match[1]
    if len(set(vertices)) != len(vertices):
        return None

    def edge(a, b):
        return ''.join(sorted((a, b)))

    sides = [edge(v, vertices[(i + 1) % len(vertices)]) for i, v in enumerate(vertices)]
    lengths = {}
    for a, b, n in re.findall(r'\b([A-Z])([A-Z])\s*=\s*(\d{1,7})(?![\w/]|[.]\d)', clean):
        key = edge(a, b)
        if not int(n) or key in lengths and lengths[key] != int(n):
            return None
        lengths[key] = int(n)
    right = set()
    for a, b, c, d in re.findall(
        r'\b([A-Z])([A-Z])\s*(?:\\perp|⊥|is perpendicular to)\s*([A-Z])([A-Z])\b', clean
    ):
        right.add(frozenset([edge(a, b), edge(c, d)]))
    for i, v in enumerate(vertices):
        if re.search(r'\\angle\s*' + v + r'\s*(?:is a right angle|=\s*90)', clean):
            right.add(frozenset([sides[i - 1], sides[i]]))
    squares = {key: value**2 for key, value in lengths.items()}
    # Propagate known legs and hypotenuses across adjoining right triangles.
    for _ in range(len(vertices)):
        for legs in right:
            if len(legs) != 2:
                continue
            a, b = sorted(legs)
            ends = sorted(set(a) ^ set(b))
            if len(ends) != 2:
                continue
            c = edge(*ends)
            if a in squares and b in squares:
                missing, square = c, squares[a] + squares[b]
            elif c in squares and (a in squares or b in squares):
                known, missing = (a, b) if a in squares else (b, a)
                square = squares[c] - squares[known]
            else:
                continue
            if square <= 0 or missing in squares and squares[missing] != square:
                return None
            squares[missing] = square
    lengths = {k: math.isqrt(v) for k, v in squares.items() if math.isqrt(v) ** 2 == v}
    if len(sides) == 4:
        for i, base in enumerate(sides):
            a, b, c = sides[i - 1], sides[(i + 1) % 4], sides[(i + 2) % 4]
            if all(frozenset([base, x]) in right for x in (a, b)) and all(x in lengths for x in (base, a, b)):
                square = lengths[base] ** 2 + (lengths[a] - lengths[b]) ** 2
                if math.isqrt(square) ** 2 != square or c in lengths and lengths[c] ** 2 != square:
                    return None
                lengths[c] = math.isqrt(square)
    if not all(s in lengths for s in sides):
        return None
    values = [lengths[s] for s in sides]
    return str(sum(values)) if 2 * max(values) < sum(values) else None
