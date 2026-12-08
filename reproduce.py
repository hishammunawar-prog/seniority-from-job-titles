"""Reproduce the tables in the report.

    python reproduce.py table3     # five models, random protocol, validation + test
    python reproduce.py table4     # grouped protocols, validation
    python reproduce.py all

Everything is deterministic: the splits are fixed at seed 42 and every model takes an
explicit seed, so a second run gives the same numbers.
"""

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from src import linear, mlp
from src.config import CLASSES, PROTOCOLS, RESULTS
from src.data import describe, load_labels, load_splits
from src.features import build
from src.metrics import label_array, macro, met, show


def prepare():
    lab = load_labels()
    splits = load_splits(lab)
    print(describe(lab))
    for proto in PROTOCOLS:
        s = splits[proto]
        print(f'{proto:22s} {len(s["train"]):4d}/{len(s["validation"]):4d}/{len(s["test"]):4d}')
    return lab, splits


def table3(lab, splits):
    """Five models on the random stratified protocol.

    Hyperparameters are the fixed settings reported in the paper, not a fresh
    validation search: a search picks up a few tenths of a point of selection bias
    and would no longer match the published table.
    """
    s = splits['random_stratified']
    tr, va, te = (lab.loc[s[k]] for k in ('train', 'validation', 'test'))
    y_tr, y_va, y_te = (label_array(f) for f in (tr, va, te))

    feats = {}
    for rep in ('word', 'char'):
        (Xtr, Xva, Xte), vocab = build(tr, [tr, va, te], rep)
        feats[f'{rep}_title'] = {'Xtr': Xtr, 'Xva': Xva, 'Xte': Xte}
        print(f'  {rep}_title vocab={vocab}  train={Xtr.shape}  val={Xva.shape}')

    rows = []

    base = DummyClassifier(strategy='most_frequent').fit(np.zeros((len(y_tr), 1)), y_tr)
    m = show('Majority baseline', met(y_va, base.predict(np.zeros((len(y_va), 1)))))
    rows.append({'model': 'Majority baseline', 'config': 'always Mid',
                 'val_acc': m['accuracy'], 'val_f1': m['macro_f1']})
    test = met(y_te, base.predict(np.zeros((len(y_te), 1))))
    rows[-1]['test_acc'], rows[-1]['test_f1'] = test['accuracy'], test['macro_f1']

    m = show('k-NN', met(y_va, KNeighborsClassifier(n_neighbors=7, metric='cosine', algorithm='brute')
                         .fit(feats['word_title']['Xtr'], y_tr)
                         .predict(feats['word_title']['Xva'])))
    rows.append({'model': 'k-NN', 'config': 'word_title, cosine, k=7',
                 'val_acc': m['accuracy'], 'val_f1': m['macro_f1']})
    test = met(y_te, KNeighborsClassifier(n_neighbors=7, metric='cosine', algorithm='brute')
               .fit(feats['word_title']['Xtr'], y_tr)
               .predict(feats['word_title']['Xte']))
    rows[-1]['test_acc'], rows[-1]['test_f1'] = test['accuracy'], test['macro_f1']

    Xw = feats['word_title']['Xtr'].toarray()
    worst = linear.grad_check(Xw[:40], y_tr[:40])
    print(f'  gradient check: max relative error {worst:.2e} '
          f'-> {"PASS" if worst < 1e-6 else "FAIL"}')

    W, b = linear.fit(Xw, y_tr, lr=0.5, l2=0.0)
    m = show('Softmax linear', met(y_va, linear.predict(W, b, feats['word_title']['Xva'].toarray())))
    rows.append({'model': 'Softmax linear', 'config': 'word_title, lr=0.5, l2=0',
                 'val_acc': m['accuracy'], 'val_f1': m['macro_f1']})
    test = met(y_te, linear.predict(W, b, feats['word_title']['Xte'].toarray()))
    rows[-1]['test_acc'], rows[-1]['test_f1'] = test['accuracy'], test['macro_f1']

    clf = LinearSVC(C=10.0, max_iter=20000, dual=True, random_state=42) \
        .fit(feats['char_title']['Xtr'], y_tr)
    m = show('Linear SVM', met(y_va, clf.predict(feats['char_title']['Xva'])))
    rows.append({'model': 'Linear SVM', 'config': 'char_title, C=10',
                 'val_acc': m['accuracy'], 'val_f1': m['macro_f1']})
    test = met(y_te, clf.predict(feats['char_title']['Xte']))
    rows[-1]['test_acc'], rows[-1]['test_f1'] = test['accuracy'], test['macro_f1']

    P, hist = mlp.fit(feats['word_title']['Xtr'].toarray(), y_tr, H=64, lr=0.5)
    m = show('Neural network', met(y_va, mlp.predict(P, feats['word_title']['Xva'].toarray())))
    print(f'  training loss: first {hist[0]:.3f} -> last {hist[-1]:.3f}')
    rows.append({'model': '2-layer network', 'config': 'word_title, hidden=64, lr=0.5',
                 'val_acc': m['accuracy'], 'val_f1': m['macro_f1']})
    test = met(y_te, mlp.predict(P, feats['word_title']['Xte'].toarray()))
    rows[-1]['test_acc'], rows[-1]['test_f1'] = test['accuracy'], test['macro_f1']

    df = pd.DataFrame(rows)
    print('\nTable 3 - random stratified protocol')
    print(df.round(3).to_string(index=False))
    df.round(4).to_csv(RESULTS / 'table3_random_protocol.csv', index=False)

    expected = {'Majority baseline': (0.548, 0.236, 0.550, 0.237),
                'k-NN': (0.875, 0.863, 0.917, 0.911),
                'Softmax linear': (0.970, 0.969, 0.953, 0.951),
                'Linear SVM': (0.970, 0.969, 0.941, 0.937),
                '2-layer network': (0.964, 0.964, 0.953, 0.950)}
    bad = []
    for r in df.itertuples():
        want = expected[r.model]
        got = (r.val_acc, r.val_f1, r.test_acc, r.test_f1)
        if max(abs(a - b) for a, b in zip(got, want)) > 1e-3:
            bad.append((r.model, got, want))
    print('\nmatch against the published table:',
          'PASS' if not bad else f'FAIL {bad}')
    return df


def table4(lab, splits):
    """Grouped protocols. k-NN (k=7, cosine) and softmax with fixed settings."""
    rows = []
    for proto in PROTOCOLS:
        s = splits[proto]
        tr, va = lab.loc[s['train']], lab.loc[s['validation']]
        y_tr, y_va = label_array(tr), label_array(va)
        for rep in ('word', 'char'):
            for use_co in (False, True):
                (Xtr, Xva), vocab = build(tr, [tr, va], rep, use_company=use_co)
                label = f"{rep}_{'title_company' if use_co else 'title'}"
                knn = KNeighborsClassifier(n_neighbors=7, metric='cosine', algorithm='brute') \
                    .fit(Xtr, y_tr).predict(Xva)
                W, b = linear.fit(Xtr.toarray(), y_tr)
                sm = linear.predict(W, b, Xva.toarray())
                rows.append({'protocol': proto, 'feature_set': label, 'vocab': vocab,
                             'knn_macro_f1': round(macro(y_va, knn), 4),
                             'softmax_macro_f1': round(macro(y_va, sm), 4)})
    df = pd.DataFrame(rows)
    print('\nTable 4 - grouped protocols (validation macro-F1)')
    print(df[['protocol', 'feature_set', 'knn_macro_f1', 'softmax_macro_f1']].to_string(index=False))
    df.to_csv(RESULTS / 'table4_grouped_protocols.csv', index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('what', choices=['table3', 'table4', 'all'], nargs='?', default='all')
    args = ap.parse_args()
    lab, splits = prepare()
    if args.what in ('table3', 'all'):
        table3(lab, splits)
    if args.what in ('table4', 'all'):
        table4(lab, splits)
    return 0


if __name__ == '__main__':
    sys.exit(main())
