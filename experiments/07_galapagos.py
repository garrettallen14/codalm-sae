"""
Experiment 07: Galapagos single-location temporal transfer (Section 4.6).

V3 only. Filter to loc=='GAL', split at 2002:
  - Classification (LogReg on shared-clan windows)
  - Representational similarity (mean SAE vectors per clan per era, cosine)
  - Nearest-centroid classification

Output: results/07_galapagos.json
"""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cosine as cosine_dist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import train_codalm, extract_last_hidden
from src.sae import train_sae, extract_sae_features
from src.data import fit_ici_tokenizer, apply_ici_tokenizer, build_temporal_windows
from src.utils import setup_logging, set_seed, get_device, NumpyEncoder

setup_logging()
logger = logging.getLogger(__name__)

N_CLUSTERS = 100
SPLIT_YEAR = 2002


def main():
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    # Load raw data
    df = pd.read_csv(ROOT / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df = df[df['clan_name'].notna() & (df['clan_name'] != '#N/A')].copy()
    df['clan_name'] = df['clan_name'].astype(str)
    df = df[df['ICI1'].notna()].copy()
    df = df[df['year'].notna()].copy()
    df['year'] = df['year'].astype(int)

    # Filter to Galapagos
    gal = df[df['loc'] == 'GAL'].copy()
    logger.info(f"Galapagos: {len(gal)} codas, years {gal['year'].min()}-{gal['year'].max()}")
    logger.info(f"  Clans: {sorted(gal['clan_name'].unique())}")

    # Split
    gal_pre = gal[gal['year'] < SPLIT_YEAR].copy()
    gal_post = gal[gal['year'] >= SPLIT_YEAR].copy()
    logger.info(f"Split at {SPLIT_YEAR}: pre={len(gal_pre)}, post={len(gal_post)}")

    pre_clans = set(gal_pre['clan_name'].unique())
    post_clans = set(gal_post['clan_name'].unique())
    shared_clans = sorted(pre_clans & post_clans)
    logger.info(f"  Shared clans: {shared_clans}")

    if len(shared_clans) < 2:
        logger.error("Need at least 2 shared clans")
        sys.exit(1)

    # K-means on pre-split only
    shared_type_to_id = {t: t + 2 for t in range(N_CLUSTERS)}
    full_vocab = N_CLUSTERS + 2

    kmeans_pre = fit_ici_tokenizer(gal_pre, n_clusters=N_CLUSTERS)
    gal_pre = apply_ici_tokenizer(gal_pre, kmeans_pre)
    gal_post = apply_ici_tokenizer(gal_post, kmeans_pre)

    # Build windows
    pre_windows, pre_meta = build_temporal_windows(gal_pre, type_to_id=shared_type_to_id)
    post_windows, post_meta = build_temporal_windows(gal_post, type_to_id=shared_type_to_id)
    logger.info(f"  Windows: pre={len(pre_windows)}, post={len(post_windows)}")

    # Filter to shared clans
    pre_idx = [i for i, m in enumerate(pre_meta) if m['clan'] in shared_clans]
    post_idx = [i for i, m in enumerate(post_meta) if m['clan'] in shared_clans]
    pre_w = [pre_windows[i] for i in pre_idx]
    pre_m = [pre_meta[i] for i in pre_idx]
    post_w = [post_windows[i] for i in post_idx]
    post_m = [post_meta[i] for i in post_idx]

    # Train CodaLM on ALL pre-split windows
    all_w_target = [w + [0] for w in pre_windows]
    model, train_loss = train_codalm(all_w_target, full_vocab, device)
    logger.info(f"CodaLM trained (loss={train_loss:.4f})")

    # Train SAE on ALL pre-split
    all_hidden = extract_last_hidden(model, pre_windows, device)
    sae, _ = train_sae(all_hidden, device=device)

    # Extract features for shared-clan subsets
    X_pre = extract_sae_features(pre_w, model, sae, device)
    X_post = extract_sae_features(post_w, model, sae, device)

    # === Part 1: Classification ===
    clan_map = {c: i for i, c in enumerate(shared_clans)}
    y_train = np.array([clan_map[m['clan']] for m in pre_m])
    y_test = np.array([clan_map[m['clan']] for m in post_m])

    scaler = StandardScaler()
    X_tr = np.nan_to_num(scaler.fit_transform(X_pre))
    X_te = np.nan_to_num(scaler.transform(X_post))

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)

    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    raw_acc = float((y_pred == y_test).mean())
    counts = Counter(y_test.tolist())
    majority = max(counts.values()) / len(y_test)
    chance = 1.0 / len(set(y_test))

    per_clan_acc = {}
    per_clan_n = {}
    for clan in shared_clans:
        idx = y_test == clan_map[clan]
        per_clan_n[clan] = int(idx.sum())
        if idx.sum() > 0:
            per_clan_acc[clan] = float((y_pred[idx] == y_test[idx]).mean())

    logger.info(f"Classification: balanced={bal_acc:.1%}, raw={raw_acc:.1%}")

    # === Part 2: Representational similarity ===
    X_pre_all = extract_sae_features(pre_windows, model, sae, device)
    X_post_all = extract_sae_features(post_windows, model, sae, device)

    clan_centroids = {}
    for clan in sorted(set(m['clan'] for m in pre_meta)):
        idx = [i for i, m in enumerate(pre_meta) if m['clan'] == clan]
        if len(idx) >= 3:
            clan_centroids[(clan, 'pre')] = X_pre_all[idx].mean(axis=0)
    for clan in sorted(set(m['clan'] for m in post_meta)):
        idx = [i for i, m in enumerate(post_meta) if m['clan'] == clan]
        if len(idx) >= 3:
            clan_centroids[(clan, 'post')] = X_post_all[idx].mean(axis=0)

    same_clan_sims = {}
    for clan in shared_clans:
        if (clan, 'pre') in clan_centroids and (clan, 'post') in clan_centroids:
            sim = 1.0 - cosine_dist(clan_centroids[(clan, 'pre')], clan_centroids[(clan, 'post')])
            same_clan_sims[clan] = float(sim)

    diff_clan_sims = []
    for c1 in shared_clans:
        for c2 in shared_clans:
            if c1 >= c2:
                continue
            for era in ['pre', 'post']:
                if (c1, era) in clan_centroids and (c2, era) in clan_centroids:
                    diff_clan_sims.append(1.0 - cosine_dist(
                        clan_centroids[(c1, era)], clan_centroids[(c2, era)]))
            if (c1, 'pre') in clan_centroids and (c2, 'post') in clan_centroids:
                diff_clan_sims.append(1.0 - cosine_dist(
                    clan_centroids[(c1, 'pre')], clan_centroids[(c2, 'post')]))
            if (c1, 'post') in clan_centroids and (c2, 'pre') in clan_centroids:
                diff_clan_sims.append(1.0 - cosine_dist(
                    clan_centroids[(c1, 'post')], clan_centroids[(c2, 'pre')]))

    mean_same = np.mean(list(same_clan_sims.values())) if same_clan_sims else 0
    mean_diff = np.mean(diff_clan_sims) if diff_clan_sims else 0
    logger.info(f"Similarity: same-clan={mean_same:.3f}, diff-clan={mean_diff:.3f}")

    # === Part 3: Nearest-centroid ===
    pre_centroids = {c: clan_centroids[(c, 'pre')] for c in shared_clans
                     if (c, 'pre') in clan_centroids}

    centroid_bal = None
    centroid_acc = None
    centroid_per_clan = {}
    if len(pre_centroids) == len(shared_clans):
        preds = []
        for i, m in enumerate(post_m):
            vec = X_post[i]
            best = min(pre_centroids.keys(), key=lambda c: cosine_dist(vec, pre_centroids[c]))
            preds.append(best)

        centroid_correct = sum(1 for p, m in zip(preds, post_m) if p == m['clan'])
        centroid_acc = centroid_correct / len(post_m)

        for clan in shared_clans:
            idx = [i for i, m in enumerate(post_m) if m['clan'] == clan]
            if idx:
                correct = sum(1 for i in idx if preds[i] == clan)
                centroid_per_clan[clan] = correct / len(idx)
        centroid_bal = float(np.mean(list(centroid_per_clan.values())))
        logger.info(f"Nearest-centroid: balanced={centroid_bal:.1%}")

    # Save
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    results = {
        'location': 'GAL',
        'split_year': SPLIT_YEAR,
        'shared_clans': shared_clans,
        'classification': {
            'balanced_accuracy': bal_acc,
            'raw_accuracy': raw_acc,
            'majority_baseline': float(majority),
            'chance': float(chance),
            'per_clan_accuracy': per_clan_acc,
            'per_clan_n': per_clan_n,
        },
        'nearest_centroid': {
            'balanced_accuracy': float(centroid_bal) if centroid_bal is not None else None,
            'raw_accuracy': float(centroid_acc) if centroid_acc is not None else None,
            'per_clan_accuracy': {k: float(v) for k, v in centroid_per_clan.items()},
        },
        'representational_similarity': {
            'same_clan_cross_era': same_clan_sims,
            'same_clan_mean': float(mean_same),
            'diff_clan_mean': float(mean_diff),
            'gap': float(mean_same - mean_diff),
        },
        'data': {
            'pre_codas': len(gal_pre),
            'post_codas': len(gal_post),
            'pre_windows': len(pre_windows),
            'post_windows': len(post_windows),
            'pre_windows_shared': len(pre_w),
            'post_windows_shared': len(post_w),
        },
    }
    with open(results_dir / "07_galapagos.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"Results saved to results/07_galapagos.json")


if __name__ == "__main__":
    main()
