"""Cohen's kappa between a blind relabelling and the frozen labels.

Fill the `your_label` column of `data/consistency_sheet_50.csv` with one of
Junior, Mid or Senior-and-above, then run:

    python kappa.py

Rows left blank are skipped, so a half-filled sheet still yields a number — it
just moves as the remainder is filled. The sheet is blind: it carries no
reference label, only the title and company.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.config import CLASSES, LABELS
from src.data import load_labels

SHEET = LABELS.parent / "consistency_sheet_50.csv"
if len(sys.argv) > 1:
    SHEET = Path(sys.argv[1])

BANDS = [
    (0.81, "almost perfect"),
    (0.61, "substantial"),
    (0.41, "moderate"),
    (0.21, "fair"),
    (0.00, "slight"),
]


def main() -> int:
    lab = load_labels()
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig")

    mine = sheet["your_label"].fillna("").astype(str).str.strip()
    bad = sorted(set(mine[(mine != "") & (~mine.isin(CLASSES))]))
    if bad:
        print("unrecognised values:", bad)
        print("allowed:", CLASSES)
        return 1

    done = mine.isin(CLASSES)
    n = int(done.sum())
    print(f"sheet: {len(sheet)} rows, {n} labelled, {len(sheet) - n} blank")
    if n < 2:
        print("\nfill `your_label` with Junior, Mid or Senior-and-above, then run again")
        return 1
    if n < len(sheet):
        print("computing on the completed subset; the figure will move as the rest is filled")

    sub = sheet[done].copy()
    sub["frozen"] = lab.loc[sub["record_id"], "seniority_label"].values
    sub["mine"] = mine[done].values

    kappa = cohen_kappa_score(sub["frozen"], sub["mine"], labels=CLASSES)
    agree = (sub["frozen"] == sub["mine"]).mean()
    band = next((name for lo, name in BANDS if kappa >= lo), "poor")

    print(f"\nraw agreement : {agree:.4f}  ({int(agree * n)}/{n})")
    print(f"Cohen's kappa : {kappa:.4f}  ({band})")

    cm = pd.DataFrame(confusion_matrix(sub["frozen"], sub["mine"], labels=CLASSES),
                      index=[f"frozen:{c}" for c in CLASSES],
                      columns=[f"mine:{c}" for c in CLASSES])
    print("\n" + cm.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
