"""
Shared utilities for CodaLM-SAE paper reproduction.
"""

import json
import logging
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


CLAN_COLORS = {
    'FP': '#22c55e', 'PALI': '#3b82f6', 'PO': '#f59e0b',
    'REG': '#a855f7', 'RI': '#ef4444', 'SH': '#06b6d4', 'SI': '#f97316',
}


def setup_logging(level="INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def classify_cv(X, y, n_splits=5, groups=None):
    """5-fold stratified CV with logistic regression. Returns mean accuracy and fold scores.

    If groups is provided, uses StratifiedGroupKFold to prevent session leakage.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = np.nan_to_num(X_scaled)
    if groups is not None:
        skf = StratifiedGroupKFold(n_splits=n_splits)
        split_args = (X_scaled, y, groups)
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_args = (X_scaled, y)
    accs = []
    for train_idx, test_idx in skf.split(*split_args):
        clf = LogisticRegression(max_iter=5000, C=1.0, solver="lbfgs", random_state=42)
        clf.fit(X_scaled[train_idx], y[train_idx])
        accs.append((clf.predict(X_scaled[test_idx]) == y[test_idx]).mean())
    return float(np.mean(accs)), accs


def compute_clan_specificity(sae_features, clan_labels, clan_names):
    """Identify clan-specific SAE features via activation enrichment.

    Returns:
        dict with:
            clan_specific_by_clan: dict mapping clan -> [feature indices]
            feature_clan_map: dict mapping feature_idx -> info
            n_specific: total number of clan-specific features
    """
    n_features = sae_features.shape[1]
    clan_specific_by_clan = {c: [] for c in clan_names}
    feature_clan_map = {}

    for fi in range(n_features):
        col = sae_features[:, fi]
        if col.max() == 0:
            continue

        clan_means = {}
        for ci, cname in enumerate(clan_names):
            clan_means[cname] = col[clan_labels == ci].mean()

        total_mean = col.mean()
        if total_mean == 0:
            continue

        dominant_clan = max(clan_means, key=clan_means.get)
        selectivity = clan_means[dominant_clan] / total_mean
        active_clans = sum(1 for v in clan_means.values()
                           if v > 0.1 * clan_means[dominant_clan])

        feature_clan_map[fi] = {
            'dominant_clan': dominant_clan,
            'selectivity': float(selectivity),
            'active_clans': active_clans,
        }

        if active_clans <= 2:
            clan_specific_by_clan[dominant_clan].append(fi)

    all_specific = []
    for feats in clan_specific_by_clan.values():
        all_specific.extend(feats)

    return {
        'clan_specific_by_clan': clan_specific_by_clan,
        'feature_clan_map': feature_clan_map,
        'n_specific': len(set(all_specific)),
        'all_specific_indices': sorted(set(all_specific)),
    }
