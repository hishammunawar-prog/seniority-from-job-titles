# Seniority from Job Titles

Code and data for *Seniority from Job Titles: Measuring How Much of the Accuracy Is Real*
(COMP4471 course project, HKUST).

The question is whether seniority can be inferred from a job title alone, and how much of the
apparent accuracy survives when leakage is removed from the evaluation split.

## Headline numbers

| Model | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| Majority baseline (always Mid) | 0.236 | 0.237 |
| k-NN, word TF-IDF, cosine, k=7 | 0.863 | 0.911 |
| Softmax linear (from scratch) | 0.969 | 0.951 |
| Linear SVM, character TF-IDF | 0.969 | 0.937 |
| 2-layer ReLU network (from scratch) | 0.964 | 0.950 |

The k-NN test figure is 0.9115 before rounding: this table and the report give 0.911,
`reproduce.py` prints 0.912. The self-check tolerance is 1e-3 for that reason.

Holding out whole title families instead of splitting at random drops the softmax model from
**0.969 to 0.779**. Roughly 19 points of the headline figure is memory of title strings rather
than seniority signal.

## What is here

```
data/
  seniority_labels_final.csv       1,123 frozen records, 9 columns
  excluded_records.csv             81 rows dropped at review, listed for audit
  consistency_sheet_50.csv         50-record blind relabelling sheet, unfilled
  splits/
    random_stratified.json         786 / 168 / 169
    company_grouped.json           799 / 168 / 156
    title_family_grouped.json      795 / 167 / 161
src/
  config.py                        paths, class names, seed
  data.py                          loading + split integrity checks
  features.py                      TF-IDF construction, fitted on training text only
  linear.py                        softmax classifier, analytic gradients, gradient check
  mlp.py                           two-layer ReLU network, backprop, mini-batch SGD
  metrics.py                       accuracy, macro-F1, per-class scores, confusion matrix
docs/
  codebook.md                      the labelling rules, reconstructed from label_notes
reproduce.py                       regenerates the tables below
kappa.py                           Cohen's kappa, once the sheet is filled
notebooks/demo.ipynb               interactive title -> prediction + nearest neighbours
notebooks/08_frozen_encoder.ipynb  MiniLM versus TF-IDF, the Section 5.5 comparison
results/                           outputs written by reproduce.py
```

## Quickstart

```bash
pip install -r requirements.txt
python reproduce.py all
```

`reproduce.py table3` runs the five models on the random split and checks the result against
the published table, printing `PASS` or `FAIL`. `reproduce.py table4` runs the grouped
protocols, prints the four-model table, checks it the same way, and then emits the
feature/company ablation grid behind Section 5.3. Everything is deterministic: splits are
fixed at seed 42 and every model takes an explicit seed, so a second run gives identical
numbers.

Expected tail of `python reproduce.py table3`:

```
Table 3 - random stratified protocol
            model                        config  val_acc  val_f1  test_acc  test_f1
Majority baseline                    always Mid    0.548   0.236     0.550    0.237
             k-NN       word_title, cosine, k=7    0.875   0.863     0.917    0.912
   Softmax linear      word_title, lr=0.5, l2=0    0.970   0.969     0.953    0.951
       Linear SVM              char_title, C=10    0.970   0.969     0.941    0.937
  2-layer network word_title, hidden=64, lr=0.5    0.964   0.964     0.953    0.950

match against the published table: PASS
```

## The demo

`notebooks/demo.ipynb` trains the same softmax on the random split (cached after the first
run) and gives you a text box. Besides the prediction it lists the three nearest training
titles, which is where the failure modes become visible:

```
Sr. Manager, Cloud Solution Marketing  ->  Mid      0.744   nearest: Solution Analyst, BICC
Internship                             ->  Mid      0.884   nearest: Camp Coordinator
Head of Data                           ->  Senior-and-above
```

The first two are real errors documented in the report: the seniority cue is a prefix the
model under-weights, or a cue that does not survive tokenisation.

## Data

The corpus is a personal LinkedIn connections export, reduced during cleaning to company, title
and connection date. Names, profile URLs and email addresses appear in no file here. The
published CSV carries title and company only; the connection date is withheld, since it
identifies individuals without being needed to reproduce any result.

Labels were produced by a written codebook applied as keyword rules — the rules that actually
fired are listed in [`docs/codebook.md`](docs/codebook.md) — with 258 ambiguous records
adjudicated by hand and 81 excluded. The 81 are listed in `data/excluded_records.csv`, so the
exclusion set can be inspected rather than taken on trust. **This makes the labels circular**:
the models read the same field the rules read, so the absolute scores measure in part how
faithfully a classifier reproduces a regular expression. The comparison between
representations and between protocols holds the label function fixed and survives that
objection; the absolute numbers should be read as an upper bound.

Inter-annotator agreement was not measured. A 50-record blind relabelling sheet was generated
and is unfilled — it is `data/consistency_sheet_50.csv`, and `python kappa.py` reports Cohen's
kappa once the `your_label` column is filled.

## The frozen-encoder experiment

`notebooks/08_frozen_encoder.ipynb` reproduces the Section 5.5 comparison (MiniLM versus
TF-IDF under matched probes). It needs `sentence-transformers` and a model download, which is
why it is a notebook rather than part of `reproduce.py`. Its conclusion — that a frozen
encoder does not beat TF-IDF at this dataset size — turns on the token-coverage measurement:
93.0% of the tokens in held-out titles already appear in training, so the title-family split
removes duplicate strings, not unseen vocabulary.

## Licence

Code released under the MIT licence. The labelled dataset is derived from personal connection
data and is provided for reproducing the reported results only.
