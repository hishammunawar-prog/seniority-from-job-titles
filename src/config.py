"""Paths, class definitions and the fixed seed used throughout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLIT_DIR = DATA / 'splits'
RESULTS = ROOT / 'results'
LABELS = DATA / 'seniority_labels_final.csv'

CLASSES = ['Junior', 'Mid', 'Senior-and-above']
CODE = {c: i for i, c in enumerate(CLASSES)}
PROTOCOLS = ['random_stratified', 'company_grouped', 'title_family_grouped']

SEED = 42
