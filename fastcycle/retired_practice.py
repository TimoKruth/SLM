"""Block practiced factual groups and wrapped question text in future independent draws."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORTS = {
    'acquisition-input-2026-12-30/facts.json': '317a4f15da070de50b1bd4ae66c2d3c569c97e4b1a1ea7158b952e7ac04c9ad9',
    'author-pairs-2026-12-31/cohort.json': 'df720666ec285c3fa2259dd96ba13b9d492912d7cb58eb1eef63b14e7d744dd0',
    'neighbors-2026-12-31/cohort.json': '96f8eda584a2511d84a2fa28550f024c4cfca704d38d9f9a8a02927a4fab598f',
}


def tokens(text):
    if not isinstance(text, str):
        raise ValueError('Expected question text')
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())


class Exclusions:
    """Match complete token sequences anywhere, including either slot in a pair."""

    def __init__(self, examples):
        groups = set()
        self._index = {}
        self.variants = 0
        for group, questions in examples:
            if not isinstance(group, str) or not group.strip() or group in groups:
                raise ValueError('Missing or repeated practice group')
            groups.add(group)
            if not isinstance(questions, (list, tuple)) or not questions:
                raise ValueError('Missing practice variants')
            for q in questions:
                words = tokens(q)
                if not words:
                    raise ValueError('Empty practice question')
                node = self._index
                for word in words:
                    node = node.setdefault(word, {})
                if None not in node:
                    self.variants += 1
                    node[None] = True
        if not groups:
            raise ValueError('Empty practice inventory')
        self.groups = frozenset(groups)

    def matches(self, text):
        words = tokens(text)
        for i, word in enumerate(words):
            node = self._index.get(word)
            while node:
                if None in node:
                    return True
                i += 1
                if i == len(words):
                    break
                node = node.get(words[i])
        return False

    def blocked_groups(self, rows):
        """Scan all (group, prompt) rows before sampling, including ineligible siblings."""
        blocked = set(self.groups)
        for group, prompt in rows:
            if not isinstance(group, str) or not group.strip():
                raise ValueError('Candidate missing group')
            if group not in blocked and self.matches(prompt):
                blocked.add(group)
        return blocked


def _read(root):
    for filename, digest in COHORTS.items():
        path = root / 'runs' / filename
        if path.resolve() != path or not path.is_file():
            raise ValueError('Expected regular practice file')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Practice file changed')
        rows = json.loads(raw)
        if not isinstance(rows, list) or len(rows) != 192:
            raise ValueError('Incomplete practice cohort')
        for row in rows:
            questions = row['questions']
            if not isinstance(questions, list) or len(questions) != 3:
                raise ValueError('Incomplete variants')
            if filename.startswith('acquisition-'):
                from .learning_data import FACT_HEADER
                from .study_memory import edit

                # Reconstruct the changed relation using only the question and its kind.
                changed = edit(dict(questions=questions, kind=row['kind'])).removeprefix(FACT_HEADER)
                questions = [*questions, changed]
            yield row['group'], questions


def exclusions():
    return Exclusions(_read(ROOT))


def verify():
    """Exercise all historical pairing layouts with placeholder targets."""
    from . import author_data

    entries = list(_read(ROOT))
    index = Exclusions(entries)
    count = 0
    for start in range(192, len(entries), author_data.SIZE):
        rows = [dict(questions=q, answer='') for _, q in entries[start : start + author_data.SIZE]]
        for request, _ in author_data.training(rows):
            if not index.matches(request.text()):
                raise ValueError('Missed practice prompt')
            count += 1
        for form in author_data.FORMS:
            for request, _, _ in author_data.cases(rows, form):
                if not index.matches(request.text()):
                    raise ValueError('Missed evaluation prompt')
                count += 1
    if len(index.groups) != 576 or count != 3840:
        raise ValueError('Incomplete practice inventory')
    print(
        f'Excluded {len(index.groups)} practice groups, {index.variants} normalized variants. Checked {count} paired prompts.'
    )


if __name__ == '__main__':
    verify()
