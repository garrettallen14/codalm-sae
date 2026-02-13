"""
Experiment 02: Same-era classification (Section 4.1).

For each version: load checkpoint, extract activations, train SAE,
5 seeds x 5-fold group-aware CV. Plus baselines.

Output: results/02_same_era.json
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import (load_checkpoint, extract_activations,
                       load_ici_checkpoint, extract_activations_ici)
from src.sae import train_sae
from src.data import (load_pacific, build_input_windows,
                      load_pacific_ici, build_ici_input_windows, build_ici_features,
                      load_pacific_learned)
from src.utils import setup_logging, set_seed, get_device, NumpyEncoder

setup_logging()
logger = logging.getLogger(__name__)

N_SEEDS = 5


def run_sae_cv(activations, y, groups_arr, cv, clf):
    """Run SAE training + CV across multiple seeds."""
    all_seed_means = []
    all_fold_scores = []
    for seed in range(N_SEEDS):
        set_seed(seed * 100 + 42)
        sae, X_sae = train_sae(activations)
        scaler = StandardScaler()
        X_scaled = np.nan_to_num(scaler.fit_transform(X_sae))
        fold_scores = cross_val_score(clf, X_scaled, y, cv=cv, groups=groups_arr)
        all_seed_means.append(fold_scores.mean())
        all_fold_scores.extend(fold_scores.tolist())
        alive = (X_sae > 0).any(axis=0).sum()
        logger.info(f"    SAE seed {seed}: {fold_scores.mean():.3f} +/- {fold_scores.std():.3f} (alive={alive})")

    seed_means = np.array(all_seed_means)
    all_folds = np.array(all_fold_scores)
    return {
        'sae_accuracy_mean': float(seed_means.mean()),
        'sae_accuracy_std': float(all_folds.std()),
        'sae_per_seed_means': [float(x) for x in all_seed_means],
        'sae_all_fold_scores': [float(x) for x in all_fold_scores],
    }


def classify_v1(device):
    """V1: researcher tokens."""
    logger.info("=== V1: Researcher tokens ===")
    df, type_to_id, vocab_size = load_pacific(ROOT)
    windows, clans, groups = build_input_windows(df, type_to_id)
    logger.info(f"V1: {len(windows)} windows, vocab={vocab_size}")

    clan_names = sorted(set(clans))
    clan_map = {c: i for i, c in enumerate(clan_names)}
    y = np.array([clan_map[c] for c in clans])
    groups_arr = np.array(groups)

    model, ckpt = load_checkpoint(ROOT / "checkpoints" / "v1" / "best.pt")
    activations = extract_activations(model, windows)

    cv = StratifiedGroupKFold(n_splits=5)
    clf = LogisticRegression(max_iter=1000, random_state=42)

    # Raw activations baseline
    X_raw = np.nan_to_num(StandardScaler().fit_transform(activations.numpy()))
    raw_scores = cross_val_score(clf, X_raw, y, cv=cv, groups=groups_arr)
    logger.info(f"  Raw activations: {raw_scores.mean():.3f}")

    # Token embeddings baseline
    token_emb_np = model.token_emb.weight.detach().numpy()
    X_emb_list = []
    for window in windows:
        embs = token_emb_np[[t for t in window if t > 0]]
        X_emb_list.append(embs.mean(axis=0) if len(embs) > 0 else np.zeros(128))
    X_emb = np.nan_to_num(StandardScaler().fit_transform(np.array(X_emb_list)))
    emb_scores = cross_val_score(clf, X_emb, y, cv=cv, groups=groups_arr)
    logger.info(f"  Token embeddings: {emb_scores.mean():.3f}")

    # Bag-of-codas baseline
    X_boc = np.zeros((len(windows), vocab_size))
    for i, window in enumerate(windows):
        for t in window:
            if t > 0:
                X_boc[i, t] += 1
    X_boc_scaled = np.nan_to_num(StandardScaler().fit_transform(X_boc))
    boc_scores = cross_val_score(clf, X_boc_scaled, y, cv=cv, groups=groups_arr)
    logger.info(f"  Bag-of-codas: {boc_scores.mean():.3f}")

    # SAE features
    sae_results = run_sae_cv(activations, y, groups_arr, cv, clf)
    logger.info(f"  SAE: {sae_results['sae_accuracy_mean']:.3f}")

    return {
        **sae_results,
        'raw_accuracy_mean': float(raw_scores.mean()),
        'raw_accuracy_std': float(raw_scores.std()),
        'emb_accuracy_mean': float(emb_scores.mean()),
        'emb_accuracy_std': float(emb_scores.std()),
        'boc_accuracy_mean': float(boc_scores.mean()),
        'boc_accuracy_std': float(boc_scores.std()),
        'n_samples': len(y),
        'n_clans': len(clan_names),
        'chance': float(1.0 / len(clan_names)),
    }


def classify_v2(device):
    """V2: continuous ICI."""
    logger.info("\n=== V2: Continuous ICI ===")
    df = load_pacific_ici(ROOT)
    windows, clans, groups = build_ici_input_windows(df)
    logger.info(f"V2: {len(windows)} windows")

    clan_names = sorted(set(clans))
    clan_map = {c: i for i, c in enumerate(clan_names)}
    y = np.array([clan_map[c] for c in clans])
    groups_arr = np.array(groups)

    model, ckpt = load_ici_checkpoint(ROOT / "checkpoints" / "v2" / "best.pt")
    activations = extract_activations_ici(model, windows)

    cv = StratifiedGroupKFold(n_splits=5)
    clf = LogisticRegression(max_iter=1000, random_state=42)

    # Raw activations baseline
    X_raw = np.nan_to_num(StandardScaler().fit_transform(activations.numpy()))
    raw_scores = cross_val_score(clf, X_raw, y, cv=cv, groups=groups_arr)
    logger.info(f"  Raw activations: {raw_scores.mean():.3f}")

    # Bag-of-ICI-stats baseline
    X_ici, ici_meta = build_ici_features(df)
    X_ici_scaled = np.nan_to_num(StandardScaler().fit_transform(X_ici))
    ici_clans = [m['clan'] for m in ici_meta]
    ici_y = np.array([sorted(set(ici_clans)).index(c) for c in ici_clans])
    ici_groups = np.array([m.get('grpvar', i) for i, m in enumerate(ici_meta)])
    ici_cv = StratifiedGroupKFold(n_splits=5)
    ici_scores = cross_val_score(clf, X_ici_scaled, ici_y, cv=ici_cv, groups=ici_groups)
    logger.info(f"  Bag-of-ICI-stats: {ici_scores.mean():.3f}")

    # SAE features
    sae_results = run_sae_cv(activations, y, groups_arr, cv, clf)
    logger.info(f"  SAE: {sae_results['sae_accuracy_mean']:.3f}")

    return {
        **sae_results,
        'raw_accuracy_mean': float(raw_scores.mean()),
        'raw_accuracy_std': float(raw_scores.std()),
        'ici_stats_accuracy_mean': float(ici_scores.mean()),
        'ici_stats_accuracy_std': float(ici_scores.std()),
        'n_samples': len(y),
        'n_clans': len(clan_names),
        'chance': float(1.0 / len(clan_names)),
    }


def classify_v3(device):
    """V3: learned K-means tokens."""
    logger.info("\n=== V3: Learned K-means tokens ===")
    df, type_to_id, vocab_size, kmeans = load_pacific_learned(ROOT)
    windows, clans, groups = build_input_windows(df, type_to_id)
    logger.info(f"V3: {len(windows)} windows, vocab={vocab_size} ({kmeans.n_clusters} clusters)")

    clan_names = sorted(set(clans))
    clan_map = {c: i for i, c in enumerate(clan_names)}
    y = np.array([clan_map[c] for c in clans])
    groups_arr = np.array(groups)

    model, ckpt = load_checkpoint(ROOT / "checkpoints" / "v3" / "best.pt")
    activations = extract_activations(model, windows)

    cv = StratifiedGroupKFold(n_splits=5)
    clf = LogisticRegression(max_iter=1000, random_state=42)

    # Raw activations baseline
    X_raw = np.nan_to_num(StandardScaler().fit_transform(activations.numpy()))
    raw_scores = cross_val_score(clf, X_raw, y, cv=cv, groups=groups_arr)
    logger.info(f"  Raw activations: {raw_scores.mean():.3f}")

    # Token embeddings baseline
    token_emb_np = model.token_emb.weight.detach().numpy()
    X_emb_list = []
    for window in windows:
        embs = token_emb_np[[t for t in window if t > 0]]
        X_emb_list.append(embs.mean(axis=0) if len(embs) > 0 else np.zeros(128))
    X_emb = np.nan_to_num(StandardScaler().fit_transform(np.array(X_emb_list)))
    emb_scores = cross_val_score(clf, X_emb, y, cv=cv, groups=groups_arr)
    logger.info(f"  Token embeddings: {emb_scores.mean():.3f}")

    # Bag-of-codas baseline
    X_boc = np.zeros((len(windows), vocab_size))
    for i, window in enumerate(windows):
        for t in window:
            if t > 0:
                X_boc[i, t] += 1
    X_boc_scaled = np.nan_to_num(StandardScaler().fit_transform(X_boc))
    boc_scores = cross_val_score(clf, X_boc_scaled, y, cv=cv, groups=groups_arr)
    logger.info(f"  Bag-of-codas: {boc_scores.mean():.3f}")

    # SAE features
    sae_results = run_sae_cv(activations, y, groups_arr, cv, clf)
    logger.info(f"  SAE: {sae_results['sae_accuracy_mean']:.3f}")

    return {
        **sae_results,
        'raw_accuracy_mean': float(raw_scores.mean()),
        'raw_accuracy_std': float(raw_scores.std()),
        'emb_accuracy_mean': float(emb_scores.mean()),
        'emb_accuracy_std': float(emb_scores.std()),
        'boc_accuracy_mean': float(boc_scores.mean()),
        'boc_accuracy_std': float(boc_scores.std()),
        'n_samples': len(y),
        'n_clans': len(clan_names),
        'chance': float(1.0 / len(clan_names)),
    }


def main():
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    results = {
        'v1': classify_v1(device),
        'v2': classify_v2(device),
        'v3': classify_v3(device),
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "02_same_era.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nResults saved to results/02_same_era.json")
    for v in ['v1', 'v2', 'v3']:
        logger.info(f"  {v.upper()} SAE: {results[v]['sae_accuracy_mean']*100:.1f}%")


if __name__ == "__main__":
    main()
