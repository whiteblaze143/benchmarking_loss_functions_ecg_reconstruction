"""Shared paths, locked definitions, reproducible clustered resampling."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
OUT = BASE / 'results'
PREVIOUS = ROOT / 'experiments/af_density_clinical_revision'
sys.path.insert(0, str(PREVIOUS / 'scripts'))
from analyze import MAN, RISK, HISTORY, MODELS, COHORTS, load, counts, fitted, estimates, km_curve, km_prob, score

SEED = 20261219
HORIZONS = np.array([15, 30, 54, 60, 120, 240]) * 60


def reference(population='holter', defined=True):
    path = MAN / ('manifest_holter_3cohort.parquet' if population == 'holter' else 'manifest_zenodo_strict_gap10s.parquet')
    data = load(path)
    return data.loc[data.d10.notna()].reset_index(drop=True) if defined else data


def patient_groups(data):
    return [[group.index.to_numpy() for _, group in part.groupby('patient_id')] for _, part in data.groupby('cohort')]


def bootstrap_sample(groups, replicate):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, replicate]))
    indices, clusters = [], []
    cluster = 0
    for cohort in groups:
        for position in rng.integers(len(cohort), size=len(cohort)):
            rows = cohort[position]
            indices.extend(rows)
            clusters.extend([cluster] * len(rows))
            cluster += 1
    return np.asarray(indices), np.asarray(clusters)


def supported(data, minimum_patients=8):
    return len(data) >= 30 and data.patient_id.nunique() >= minimum_patients and data.terminated.sum() >= 10
