"""Aggregate only internal task metrics, preserving partial and unscored denominators."""

from collections import Counter, defaultdict
from html import escape

from slm.breadth import EVALUATION_SOURCE_FAMILY

from .storage import write, write_text
from .tasks import grade


def score_response(task, response, scorer):
    reason = response['stop_reason']
    if not isinstance(response['text'], str) or reason not in {
        'unsupported_context',
        'eos',
        'output_limit',
        'context_limit',
    }:
        raise ValueError('Invalid backend response')
    if reason == 'unsupported_context':
        return dict(status='unscored_unsupported_context', correct=None)
    return grade(task, response['text'], scorer)


def compact(result):
    return {key: result[key] for key in ('source', 'stop_reason', 'grade')}


def counts():
    return dict(attempted=0, scored=0, correct=0, format_errors=0, unscored=0, cutoffs=0, unsupported=0)


def summarize(plan, results, status, error=None):
    by_source = defaultdict(counts)
    for source, selected in plan.get('source_counts', {}).items():
        by_source[source]['selected'] = selected
    for result in results:
        row = by_source[result['source']]
        row['attempted'] += 1
        row['cutoffs'] += result['stop_reason'] in {'output_limit', 'context_limit'}
        row['unsupported'] += result['stop_reason'] == 'unsupported_context'
        metric = result['grade']
        row['format_errors'] += metric['status'] == 'format_error'
        if metric['correct'] is None:
            row['unscored'] += 1
        else:
            row['scored'] += 1
            row['correct'] += metric['correct']
    by_family = defaultdict(Counter)
    for source, row in by_source.items():
        by_family[EVALUATION_SOURCE_FAMILY.get(source, 'unmapped')].update(row)
    complete = (
        status == 'completed'
        and len(results) == plan['tasks']
        and not any(v['unsupported'] for v in by_source.values())
    )
    return dict(
        status=status,
        error=error,
        selected=plan['tasks'],
        attempted=len(results),
        generation_coverage_complete=complete,
        all_answers_ended_naturally=complete and all(r['stop_reason'] == 'eos' for r in results),
        official_artificial_analysis_score=False,
        by_family=dict(by_family),
        by_source=dict(by_source),
        stop_reasons=dict(Counter(r['stop_reason'] for r in results)),
        remaining=plan['tasks'] - len(results),
        full_suite_accuracy=None,
        interpretation='Internal item counts only. Partial subsets cannot establish full-suite rankings. External graders remain unscored.',
    )


def table(label, rows):
    yield f'| {label} | Attempted / selected | Correct / scored | Format errors | Cutoffs | Unsupported | Unscored |'
    yield '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'
    for name, row in sorted(rows.items()):
        title = ' '.join(escape(name).split()).replace('|', '&#124;')
        yield (
            f'| {title} | {row["attempted"]}/{row.get("selected", "unknown")} | '
            f'{row["correct"]}/{row["scored"]} | {row["format_errors"]} | {row["cutoffs"]} | '
            f'{row["unsupported"]} | {row["unscored"]} |'
        )


def markdown(summary):
    lines = [
        '# Configurable evaluation',
        '',
        summary['interpretation'],
        '',
        f'Run {summary["status"]}. Attempted {summary["attempted"]}/{summary["selected"]}.',
        f'Generation coverage complete: {summary["generation_coverage_complete"]}.',
        '',
        '## Capability families',
        '',
        *table('Family', summary['by_family']),
        '',
        '## Sources',
        '',
        *table('Source', summary['by_source']),
    ]
    if summary['error']:
        lines += ['', 'Stopped: ' + escape(summary['error'])]
    return '\n'.join(lines) + '\n'


def report(run, plan, results, status, plan_hash, responses_hash, error=None):
    summary = summarize(plan, results, status, error)
    summary.update(plan_sha256=plan_hash, responses_sha256=responses_hash)
    write(run / 'summary.json', summary)
    write_text(run / 'REPORT.md', markdown(summary))
    return summary
