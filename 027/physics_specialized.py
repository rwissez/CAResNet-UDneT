"""Dedicated physics classifiers trained on the frozen 60-feature vectors."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOOTH = np.array([1, 2, 4])


def transform(features):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != 60 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("physics features must be finite nonnegative [N,60]")
    return np.log1p(x)


def _fit(x, y, balanced=False):
    if np.unique(y).size < 2:
        raise ValueError("need at least two classes")
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight="balanced" if balanced else None,
        max_iter=2000, random_state=0)).fit(transform(x), y)


def fit_coarse(x, y, balanced=False):
    return _fit(x, np.isin(y, TOOTH).astype(int), balanced)


def fit_tooth3(x, y):
    y = np.asarray(y)
    mask = np.isin(y, TOOTH)
    if not np.array_equal(np.unique(y[mask]), TOOTH):
        raise ValueError("all three tooth labels required")
    return _fit(np.asarray(x)[mask], y[mask], True)


def fit_two_stage(x, y):
    y = np.asarray(y)
    mask = np.isin(y, TOOTH)
    miss = _fit(np.asarray(x)[mask], (y[mask] == 2).astype(int))
    wb = _fit(np.asarray(x)[np.isin(y, [1, 4])], (y[np.isin(y, [1, 4])] == 4).astype(int), True)
    return miss, wb


def predict_two_stage(models, x):
    miss, wb = models
    pm = miss.predict_proba(transform(x))[:, 1]
    pw = wb.predict_proba(transform(x))[:, 1]
    return np.column_stack([(1 - pm) * (1 - pw), pm, (1 - pm) * pw])
