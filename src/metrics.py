"""Evaluation helpers. Macro-F1 is the headline metric throughout."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .config import CLASSES


def met(y_true, y_pred):
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)),
        'per_class': {c: {'P': float(pr[i]), 'R': float(rc[i]), 'F1': float(f1[i])}
                      for i, c in enumerate(CLASSES)},
        'confusion': confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def show(name, m):
    per = ' '.join(f'{c[:3]}={m["per_class"][c]["F1"]:.3f}' for c in CLASSES)
    print(f'{name:22s} acc={m["accuracy"]:.3f}  macro-F1={m["macro_f1"]:.3f}  {per}')
    return m


def macro(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0))


def label_array(df):
    from .config import CODE
    return df['seniority_label'].map(CODE).to_numpy()


def stacked(rows):
    return np.vstack(rows)
