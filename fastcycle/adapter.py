"""A question-only interface to Fresh47. No task IDs, dataset names or answer keys."""

import re
import time

from benchmark_eval.tasks import extract
from screening.prepare import need

from .calculation import perimeter, table
from .decoding import decode
from .select_worker import score_batch
from .selection import choose

SUFFIX = re.compile(
    r'\n\nYou may explain your reasoning\. End with exactly one line in this format:\nFinal answer: <([^<>\n]+)>\nDo not put Markdown formatting around that final line\.\Z'
)


def split_request(prompt):
    match = SUFFIX.search(prompt)
    if not match:
        return prompt, None
    return prompt[: match.start()], match[1]


def displayed(question):
    lines = question.rstrip().splitlines()
    if lines and lines[-1] == '"':
        lines.pop()
    found = []
    for line in reversed(lines):
        match = re.fullmatch(r'([A-Z1-9])[.)]\s*(\S.*)', line)
        if not match:
            break
        found.append((match[1], match[2].strip(), line.strip()))
    found.reverse()
    if not 2 <= len(found) <= 8:
        return []
    labels = ''.join(row[0] for row in found)
    if not any(seq.startswith(labels) for seq in ('ABCDEFGH', '12345678')):
        return []
    if len(set(t.casefold() for _, t, _ in found)) != len(found):
        return []
    return found


def support(question, evidence):
    if '\nTable:\n' in question:
        value = table(question)
        if value is not None:
            return 'table', value
    if 'perimeter' in question.lower():
        value = perimeter(question)
        if value is not None:
            return 'geometry', value
    return evidence.answer(question)


def final(text, contract):
    if contract is None:
        return text
    value = extract(text)
    if not value:
        return text
    if 'emotion labels' in contract:
        value = value.replace(';', ',')
    return 'Final answer: ' + value


def predict(model, tok, request, evidence, guard):
    start = time.monotonic()
    question, contract = split_request(request)
    prefix = '<bos><question>\n' + question + '\n<answer>\n'
    ids = tok.encode(prefix).ids
    limit = model.config.context - len(tok.encode('<bos><question>\n' + request + '\n<answer>\n').ids)
    need(limit > 0 and len(ids) < model.config.context, 'Request too long')
    options = displayed(question) if contract else []
    guard()
    if options:
        examples = []
        for _, text, full in options:
            # Training uses the entire displayed line on parenthesized math options.
            target = full if full[1] == ')' else text
            encoded = tok.encode(prefix + target + '<eos>').ids
            need(encoded[: len(ids)] == ids and len(encoded) <= model.config.context, 'Option overflow')
            examples.append((ids, encoded[len(ids) :]))
        scores = score_batch(model, examples)
        index = choose(scores, [len(target) for _, target in examples], True)
        _, text, full = options[index]
        value = full if 'letter followed by' in contract else text
        method = 'choice'
    else:
        stops = {tok.token_to_id(t) for t in ('<eos>', '<bos>', '<pad>', '<question>')}
        output = decode(model, [ids], min(256, limit), guard, stops)[0]
        value = tok.decode(output)
        method = 'greedy'
    native = final(value, contract)
    extra = support(question, evidence) if contract and not options else None
    answer = final(extra[1], contract) if extra else native
    guard()
    for response in (native, answer):
        need(len(tok.encode(response).ids) <= limit, 'Rendered answer exceeds context')
    return dict(
        native=native,
        method=method,
        answer=answer,
        assistance=extra[0] if extra else None,
        budget=limit,
        seconds=time.monotonic() - start,
    )
