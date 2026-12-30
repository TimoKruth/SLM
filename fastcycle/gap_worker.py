"""Answer each private question once per distinct route. Reuse unchanged outputs."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from benchmark_eval.storage import sha, write
from screening.prepare import need
from screening.worker import progress
from slm.artifacts import load_tokenizer
from tools.screen_report import read

from . import gap
from .adapter import support
from .candidate_model import head
from .joint_batch import chunks, pad
from .joint_inference import answer
from .options import LIMIT, encode_options, parse_options
from .route_adapter import compose
from .study_gap import HEADS, RECIPE, SHORT, SUFFIX, close, lookup, parent, rerank


def verify_choices(model, networks, tok, prompt, base, guard):
    import mlx.core as mx

    parsed = parse_options(prompt)
    item = encode_options(tok, parsed)
    n = len(item.options)
    h = np.zeros((1, LIMIT, model.backbone.config.dim), dtype=np.float32)
    dual = np.zeros((1, LIMIT, 2), dtype=np.float32)
    dual[0, :n] = np.array(base['scores']).T
    for group in chunks([(i, item.prefix + option) for i, option in enumerate(item.options)], 16, 4096):
        guard()
        state = model.features(mx.array(pad([s for _, s in group])))
        idx = mx.array([len(s) - 1 for _, s in group])[:, None, None]
        selected = np.asarray(mx.contiguous(mx.take_along_axis(state, idx, axis=1)))
        for (i, _), v in zip(group, selected, strict=True):
            h[0, i] = v[0]
    values = [
        net(mx.array(h), mx.array(dual), mx.array(np.arange(LIMIT)[None, :] < n))[0, :n].tolist()
        for net in networks
    ]
    return values, parsed.answers[rerank(base['scores'], values)]


def replacement(tok, original, method, text, start):
    elapsed = original['seconds'] + time.monotonic() - start
    return dict(
        generated=text,
        generated_tokens=len(tok.encode(text).ids),
        method=method,
        stop_reason=method,
        token_budget=256,
        seconds=elapsed,
        first_token_seconds=elapsed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--phase', choices=['panel'], required=True)
    run = parser.parse_args().run
    guard = gap.init(run, 'panel', RECIPE['seconds'], globals()['_slm_perf'])
    import mlx.core as mx

    from slm.model import ModelConfig

    from .gap_reference import LOCK, verify_lock
    from .joint_model import JointModel

    index = verify_lock(sha(LOCK))
    auth = read(run / 'authorization.json')
    need(index['slm'] == auth['plan_sha256'] and index['locked'] <= auth['start'], 'Unfrozen models')
    tok = load_tokenizer(parent())
    evidence = lookup(tok)
    model = JointModel(ModelConfig(**parent().config), 4)
    model.load_weights(str(gap.WEIGHTS))
    model.eval()
    short = compose(model, (SHORT, read(run / 'plan.json')['coverage']['short']))
    networks = []
    for path in HEADS:
        net = head('curriculum', model.backbone.config.dim)
        net.load_weights(str(path))
        net.eval()
        networks.append(net)
    mx.eval(model.parameters(), *[net.parameters() for net in networks])
    questions = read(run / 'requests.json')
    path = run / 'answers.jsonl'
    with path.open('x') as out:
        for i, q in enumerate(questions):
            guard()
            deadline = min(time.time() + 240, auth['deadline'])
            p = q['prompt'].removesuffix(SUFFIX)
            base = answer(model, tok, p, 256, deadline)
            primary = answer(short, tok, p, 256, deadline) if base['method'] == 'causal' else base
            gate = assisted = primary
            verifier = None
            if base['method'] == 'option':
                if close(np.mean(np.array(base['scores'], dtype=np.float32), axis=0)):
                    start = time.monotonic()
                    verifier, text = verify_choices(model, networks, tok, p, base, guard)
                    gate = replacement(tok, base, 'option', text, start)
            else:
                start = time.monotonic()
                extra = support(p, evidence)
                if extra and len(tok.encode(extra[1]).ids) <= 256 and extra[1].strip():
                    assisted = replacement(tok, primary, *extra, start)
            guard()
            need(time.time() < deadline, 'Question timeout')
            row = dict(index=i, base=base, primary=primary, gate=gate, assisted=assisted, verifier=verifier)
            out.write(json.dumps(row, allow_nan=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
            progress(run, 'panel', completed=i + 1, total=len(questions))
    write(
        run / 'journal.json',
        dict(sha256=sha(path), items=len(questions), peak_mib=round(mx.get_peak_memory() / 2**20, 2)),
    )
    guard()


if __name__ == '__main__':
    main()
