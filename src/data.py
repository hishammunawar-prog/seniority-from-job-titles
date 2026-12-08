"""Loading and integrity checks for the frozen label set and the saved splits."""

import json

import pandas as pd

from .config import LABELS, PROTOCOLS, SPLIT_DIR, CLASSES


def load_labels():
    lab = pd.read_csv(LABELS, encoding='utf-8-sig')
    return lab.set_index('record_id', drop=False)


def load_splits(lab):
    """Load the three protocols and assert that each one is a true partition."""
    splits = {}
    for proto in PROTOCOLS:
        with open(SPLIT_DIR / f'{proto}.json') as fh:
            s = json.load(fh)
        tr, va, te = (set(s[k]) for k in ('train', 'validation', 'test'))
        assert not (tr & va) and not (tr & te) and not (va & te), f'{proto}: subsets overlap'
        assert len(tr | va | te) == len(lab), f'{proto}: does not cover every record'
        splits[proto] = s
    return splits


def describe(lab):
    counts = lab['seniority_label'].value_counts().reindex(CLASSES)
    lines = [f'rows: {len(lab)}']
    for c in CLASSES:
        lines.append(f'  {c:18s} {counts[c]:5d}  {counts[c] / len(lab):6.1%}')
    return '\n'.join(lines)
