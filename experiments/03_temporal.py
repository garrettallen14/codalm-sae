"""
Experiment 03: Temporal transfer (Section 4.2).

For each version, for each split year in [1998-2002]:
  - Split data by year, train CodaLM+SAE on pre-split, classify post-split.
  - V3: fit K-means on pre-split only (clean — no temporal leakage).
Also: ICI acoustic baseline (raw timing features, same for all).

Output: results/03_temporal.json
"""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import (train_codalm, extract_last_hidden,
                       train_ici_codalm, extract_last_hidden_ici)
from src.sae import train_sae, extract_sae_features, extract_sae_features_ici
from src.data import (load_pacific, build_temporal_windows,
                      load_pacific_ici, build_ici_temporal_windows, D_INPUT,
                      fit_ici_tokenizer, apply_ici_tokenizer,
                      build_ici_features)
from src.utils import setup_logging, set_seed, get_device, NumpyEncoder

setup_logging()
logger = logging.getLogger(__name__)

SPLIT_YEARS = [1998, 1999, 2000, 2001, 2002]
N_CLUSTERS = 100


def run_transfer_token(train_windows, train_meta, test_windows, test_meta,
                       clan_names, vocab_size, device):
    """Train SimpleCodaLM+SAE on train set, classify test set (v1/v3)."""
    train_w_target = [w + [0] for w in train_windows]
    model, _ = train_codalm(train_w_target, vocab_size, device)
    all_hidden = extract_last_hidden(model, train_windows, device)
    sae, X_train = train_sae(all_hidden, device=device)
    X_test = extract_sae_features(test_windows, model, sae, device)

    clan_map = {c: i for i, c in enumerate(clan_names)}
    y_train = np.array([clan_map[m['clan']] for m in train_meta])
    y_test = np.array([clan_map[m['clan']] for m in test_meta])

    scaler = StandardScaler()
    X_tr = np.nan_to_num(scaler.fit_transform(X_train))
    X_te = np.nan_to_num(scaler.transform(X_test))

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)

    return {
        'raw_accuracy': float((y_pred == y_test).mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'majority_baseline': float(max(Counter(y_test.tolist()).values()) / len(y_test)),
        'chance': float(1.0 / len(set(y_test))),
    }


def run_transfer_ici(train_windows, train_meta, test_windows, test_meta,
                     clan_names, device):
    """Train ICICodaLM+SAE on train set, classify test set (v2)."""
    train_w_target = []
    for w in train_windows:
        pad = np.zeros((1, D_INPUT), dtype=np.float32)
        train_w_target.append(np.concatenate([w, pad], axis=0))

    model, _ = train_ici_codalm(train_w_target, device)
    all_hidden = extract_last_hidden_ici(model, train_windows, device)
    sae, X_train = train_sae(all_hidden, device=device)
    X_test = extract_sae_features_ici(test_windows, model, sae, device)

    clan_map = {c: i for i, c in enumerate(clan_names)}
    y_train = np.array([clan_map[m['clan']] for m in train_meta])
    y_test = np.array([clan_map[m['clan']] for m in test_meta])

    scaler = StandardScaler()
    X_tr = np.nan_to_num(scaler.fit_transform(X_train))
    X_te = np.nan_to_num(scaler.transform(X_test))

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)

    return {
        'raw_accuracy': float((y_pred == y_test).mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'majority_baseline': float(max(Counter(y_test.tolist()).values()) / len(y_test)),
        'chance': float(1.0 / len(set(y_test))),
    }


def run_ici_baseline(df, split_year):
    """ICI acoustic baseline for one temporal split."""
    df_pre = df[df['year'] < split_year]
    df_post = df[df['year'] >= split_year]

    X_pre, meta_pre = build_ici_features(df_pre)
    X_post, meta_post = build_ici_features(df_post)

    if len(X_pre) < 50 or len(X_post) < 50:
        return None

    pre_clans = set(m['clan'] for m in meta_pre)
    post_clans = set(m['clan'] for m in meta_post)
    shared_clans = sorted(pre_clans & post_clans)
    if len(shared_clans) < 2:
        return None

    pre_idx = [i for i, m in enumerate(meta_pre) if m['clan'] in shared_clans]
    post_idx = [i for i, m in enumerate(meta_post) if m['clan'] in shared_clans]

    clan_map = {c: i for i, c in enumerate(shared_clans)}
    y_pre = np.array([clan_map[meta_pre[i]['clan']] for i in pre_idx])
    y_post = np.array([clan_map[meta_post[i]['clan']] for i in post_idx])

    pipe = Pipeline([('scaler', StandardScaler()),
                     ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    pipe.fit(X_pre[pre_idx], y_pre)
    y_pred = pipe.predict(X_post[post_idx])

    return {
        'balanced_accuracy': float(balanced_accuracy_score(y_post, y_pred)),
        'raw_accuracy': float((y_pred == y_post).mean()),
    }


def filter_shared_clans(windows, meta, shared_clans):
    """Filter windows to shared clans only."""
    idx = [i for i, m in enumerate(meta) if m['clan'] in shared_clans]
    return [windows[i] for i in idx], [meta[i] for i in idx]


def main():
    device = get_device()
    logger.info(f"Device: {device}")

    # Load data for each version
    df_v1, type_to_id_v1, vocab_v1 = load_pacific(ROOT)
    df_v1 = df_v1[df_v1['year'].notna()].copy()
    df_v1['year'] = df_v1['year'].astype(int)

    df_v2 = load_pacific_ici(ROOT)
    df_v2 = df_v2[df_v2['year'].notna()].copy()
    df_v2['year'] = df_v2['year'].astype(int)

    # For v3 we need the raw ICI data (to fit K-means per split)
    df_v3_raw = pd.read_csv(ROOT / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df_v3_raw = df_v3_raw[df_v3_raw['clan_name'].notna() & (df_v3_raw['clan_name'] != '#N/A')].copy()
    df_v3_raw['clan_name'] = df_v3_raw['clan_name'].astype(str)
    df_v3_raw = df_v3_raw[df_v3_raw['ICI1'].notna()].copy()
    df_v3_raw = df_v3_raw[df_v3_raw['year'].notna()].copy()
    df_v3_raw['year'] = df_v3_raw['year'].astype(int)

    # Shared type_to_id for v3
    shared_type_to_id = {t: t + 2 for t in range(N_CLUSTERS)}
    full_vocab = N_CLUSTERS + 2

    # ICI baseline data
    df_ici = df_v3_raw.copy()

    v1_details, v2_details, v3_details, ici_details = [], [], [], []
    v1_bals, v2_bals, v3_bals, ici_bals = [], [], [], []

    for split_year in SPLIT_YEARS:
        logger.info(f"\n--- Split at {split_year} ---")
        set_seed(42)

        # === V1 ===
        pre_w, pre_m = build_temporal_windows(df_v1[df_v1['year'] < split_year], type_to_id=type_to_id_v1)
        post_w, post_m = build_temporal_windows(df_v1[df_v1['year'] >= split_year], type_to_id=type_to_id_v1)
        if len(pre_w) >= 50 and len(post_w) >= 50:
            shared = sorted(set(m['clan'] for m in pre_m) & set(m['clan'] for m in post_m))
            if len(shared) >= 2:
                pre_wf, pre_mf = filter_shared_clans(pre_w, pre_m, shared)
                post_wf, post_mf = filter_shared_clans(post_w, post_m, shared)
                r = run_transfer_token(pre_wf, pre_mf, post_wf, post_mf, shared, vocab_v1, device)
                v1_bals.append(r['balanced_accuracy'])
                v1_details.append({'split_year': split_year, **r, 'n_shared_clans': len(shared)})
                logger.info(f"  V1: {r['balanced_accuracy']:.3f}")

        # === V2 ===
        set_seed(42)
        pre_w, pre_m = build_ici_temporal_windows(df_v2[df_v2['year'] < split_year])
        post_w, post_m = build_ici_temporal_windows(df_v2[df_v2['year'] >= split_year])
        if len(pre_w) >= 50 and len(post_w) >= 50:
            shared = sorted(set(m['clan'] for m in pre_m) & set(m['clan'] for m in post_m))
            if len(shared) >= 2:
                pre_wf, pre_mf = filter_shared_clans(pre_w, pre_m, shared)
                post_wf, post_mf = filter_shared_clans(post_w, post_m, shared)
                r = run_transfer_ici(pre_wf, pre_mf, post_wf, post_mf, shared, device)
                v2_bals.append(r['balanced_accuracy'])
                v2_details.append({'split_year': split_year, **r, 'n_shared_clans': len(shared)})
                logger.info(f"  V2: {r['balanced_accuracy']:.3f}")

        # === V3 (clean K-means: fit on pre-split only) ===
        set_seed(42)
        df_pre = df_v3_raw[df_v3_raw['year'] < split_year].copy()
        df_post = df_v3_raw[df_v3_raw['year'] >= split_year].copy()
        if len(df_pre) >= 100 and len(df_post) >= 100:
            kmeans_pre = fit_ici_tokenizer(df_pre, n_clusters=N_CLUSTERS)
            df_pre = apply_ici_tokenizer(df_pre, kmeans_pre)
            df_post = apply_ici_tokenizer(df_post, kmeans_pre)

            pre_w, pre_m = build_temporal_windows(df_pre, type_to_id=shared_type_to_id)
            post_w, post_m = build_temporal_windows(df_post, type_to_id=shared_type_to_id)

            if len(pre_w) >= 50 and len(post_w) >= 50:
                shared = sorted(set(m['clan'] for m in pre_m) & set(m['clan'] for m in post_m))
                if len(shared) >= 2:
                    pre_wf, pre_mf = filter_shared_clans(pre_w, pre_m, shared)
                    post_wf, post_mf = filter_shared_clans(post_w, post_m, shared)
                    r = run_transfer_token(pre_wf, pre_mf, post_wf, post_mf, shared, full_vocab, device)
                    v3_bals.append(r['balanced_accuracy'])
                    v3_details.append({'split_year': split_year, **r, 'n_shared_clans': len(shared)})
                    logger.info(f"  V3: {r['balanced_accuracy']:.3f}")

        # === ICI baseline ===
        r_ici = run_ici_baseline(df_ici, split_year)
        if r_ici:
            ici_bals.append(r_ici['balanced_accuracy'])
            ici_details.append({'split_year': split_year, **r_ici})
            logger.info(f"  ICI baseline: {r_ici['balanced_accuracy']:.3f}")

    # Summary
    def summarize(bals):
        arr = np.array(bals) if bals else np.array([0])
        return {'balanced_mean': float(arr.mean()), 'balanced_std': float(arr.std()),
                'balanced_all': [float(x) for x in bals]}

    results = {
        'v1': {**summarize(v1_bals), 'split_details': v1_details},
        'v2': {**summarize(v2_bals), 'split_details': v2_details},
        'v3': {**summarize(v3_bals), 'split_details': v3_details},
        'ici_baseline': {**summarize(ici_bals), 'split_details': ici_details},
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "03_temporal.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nResults saved to results/03_temporal.json")
    for v in ['v1', 'v2', 'v3', 'ici_baseline']:
        logger.info(f"  {v}: {results[v]['balanced_mean']*100:.1f}% +/- {results[v]['balanced_std']*100:.1f}%")


if __name__ == "__main__":
    main()
