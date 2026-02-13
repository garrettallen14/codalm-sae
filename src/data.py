"""
Data loading and preprocessing for Pacific and Dominica coda datasets.

Unified data module for all three tokenization strategies:
  v1: Researcher-assigned coda types
  v2: Continuous ICI vectors (ICI1-ICI9)
  v3: Learned K-means tokens from ICI vectors
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans


ICI_COLS = [f'ICI{i}' for i in range(1, 10)]
D_INPUT = 9


# ---------------------------------------------------------------------------
# V3: Learned tokenization (K-means on ICI vectors)
# ---------------------------------------------------------------------------

def fit_ici_tokenizer(df, n_clusters=100, random_state=42):
    """Fit K-means on ICI1-ICI9 vectors to learn coda types from data."""
    ici_vectors = df[ICI_COLS].fillna(0.0).values.astype(np.float32)
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    kmeans.fit(ici_vectors)
    return kmeans


def apply_ici_tokenizer(df, kmeans):
    """Apply fitted K-means to assign learned token IDs.
    Replaces 'coda_type' column with cluster assignments.
    """
    ici_vectors = df[ICI_COLS].fillna(0.0).values.astype(np.float32)
    df = df.copy()
    df['coda_type'] = kmeans.predict(ici_vectors)
    return df


def load_pacific_learned(root, n_clusters=100):
    """Load Pacific data with learned K-means tokenization (v3).

    Returns:
        df, type_to_id, vocab_size, kmeans
    """
    df = pd.read_csv(root / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df = df[df['clan_name'].notna() & (df['clan_name'] != '#N/A')].copy()
    df['clan_name'] = df['clan_name'].astype(str)
    df = df[df['ICI1'].notna()].copy()

    kmeans = fit_ici_tokenizer(df, n_clusters=n_clusters)
    df = apply_ici_tokenizer(df, kmeans)

    learned_types = sorted(df['coda_type'].unique())
    type_to_id = {t: i + 2 for i, t in enumerate(learned_types)}
    vocab_size = len(learned_types) + 2  # 0=PAD, 1=unused
    return df, type_to_id, vocab_size, kmeans


# ---------------------------------------------------------------------------
# V1: Researcher-assigned tokenization
# ---------------------------------------------------------------------------

def load_pacific(root):
    """Load Pacific coda data with researcher-assigned types (v1).

    Returns:
        df, type_to_id, vocab_size
    """
    df = pd.read_csv(root / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df = df[df['clan_name'].notna() & (df['clan_name'] != '#N/A')].copy()
    df['clan_name'] = df['clan_name'].astype(str)
    df = df[df['coda_type'].notna()].copy()
    df['coda_type'] = df['coda_type'].astype(int)
    coda_types = sorted(df['coda_type'].unique())
    type_to_id = {t: i + 2 for i, t in enumerate(coda_types)}
    vocab_size = len(coda_types) + 2
    return df, type_to_id, vocab_size


def load_pacific_nclicks(root):
    """Load Pacific data preprocessed for nClicks tokenization (v1 cross-ocean)."""
    df = pd.read_csv(root / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df = df[df['clan_name'].notna() & (df['clan_name'] != '#N/A')].copy()
    df['clan_name'] = df['clan_name'].astype(str)
    df = df[df['nclicks'].notna()].copy()
    df['nClicks'] = df['nclicks'].astype(int)
    return df


# ---------------------------------------------------------------------------
# V2: Continuous ICI vector pipeline
# ---------------------------------------------------------------------------

def load_pacific_ici(root):
    """Load Pacific coda data filtered for ICI analysis (v2).

    Returns:
        df with valid clan_name and non-null ICI1. NaN ICI columns filled with 0.0.
    """
    df = pd.read_csv(root / "data" / "pacific" / "pacific_coda_data.csv", low_memory=False)
    df = df[df['clan_name'].notna() & (df['clan_name'] != '#N/A')].copy()
    df['clan_name'] = df['clan_name'].astype(str)
    df = df[df['ICI1'].notna()].copy()

    for col in ICI_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0).astype(float)
        else:
            df[col] = 0.0

    return df


def _extract_ici_matrix(group):
    """Extract (N, 9) ICI matrix from a DataFrame group."""
    return group[ICI_COLS].values.astype(np.float32)


def build_ici_windows(df, context_length=32):
    """Build sliding-window ICI sequences with targets for training (v2).

    Each window is (context_length+1, d_input).

    Returns:
        windows: list of np.ndarray, each shape (context_length+1, d_input)
        clans: list of clan label strings
    """
    windows = []
    clans = []
    for _, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        icis = _extract_ici_matrix(group)
        n = len(icis)
        for i in range(0, n - context_length, context_length // 2):
            chunk = icis[i:i + context_length + 1]
            if len(chunk) < 3:
                continue
            if len(chunk) < context_length + 1:
                pad = np.zeros((context_length + 1 - len(chunk), D_INPUT), dtype=np.float32)
                chunk = np.concatenate([chunk, pad], axis=0)
            windows.append(chunk[:context_length + 1])
            clans.append(clan)
    return windows, clans


def build_ici_input_windows(df, context_length=32):
    """Build input-only ICI windows for activation extraction (v2).

    Returns:
        windows: list of np.ndarray, each shape (context_length, d_input)
        clans: list of clan label strings
        groups: list of grpvar session IDs
    """
    windows = []
    clans = []
    groups = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        icis = _extract_ici_matrix(group)
        n = len(icis)
        for i in range(0, n - context_length, context_length // 2):
            chunk = icis[i:i + context_length + 1]
            if len(chunk) < 3:
                continue
            if len(chunk) < context_length + 1:
                pad = np.zeros((context_length + 1 - len(chunk), D_INPUT), dtype=np.float32)
                chunk = np.concatenate([chunk, pad], axis=0)
            windows.append(chunk[:context_length])
            clans.append(clan)
            groups.append(grpvar)
    return windows, clans, groups


def build_ici_temporal_windows(df, context_length=32):
    """Build ICI input windows with temporal metadata (v2).

    Returns:
        windows: list of np.ndarray, each shape (context_length, d_input)
        meta: list of dicts with 'clan' and 'year' keys
    """
    windows = []
    meta = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        year = int(group['year'].iloc[0]) if 'year' in group.columns else 0
        icis = _extract_ici_matrix(group)
        n = len(icis)
        for i in range(0, n - context_length, context_length // 2):
            window = icis[i:i + context_length]
            if len(window) == context_length:
                windows.append(window)
                meta.append({'clan': clan, 'year': year})
    return windows, meta


def load_dominica_ici(root):
    """Load Dominica coda data with ICI vectors (v2 cross-ocean).

    Returns:
        df with 'clan_name', 'group', and ICI1-ICI9 columns. None if ICI unavailable.
    """
    df = pd.read_csv(root / "data" / "dominica" / "DominicaCodas.csv")
    df = df[df['Clan'].notna()].copy()
    df['clan_name'] = df['Clan'].astype(str)
    df['group'] = df['Date'].astype(str)

    available_ici = []
    for col in ICI_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0).astype(float)
            available_ici.append(col)
        else:
            lower = col.lower()
            if lower in df.columns:
                df[col] = df[lower].fillna(0.0).astype(float)
                available_ici.append(col)
            else:
                df[col] = 0.0

    if not available_ici:
        return None

    return df


def build_dominica_ici_windows(df, context_length=32):
    """Build ICI input windows from Dominica data (v2 cross-ocean).

    Returns:
        windows: list of np.ndarray, each shape (context_length, d_input)
        meta: list of dicts with 'clan' and 'group' keys
    """
    windows = []
    meta = []
    for grp, group in df.groupby('group'):
        clan = str(group['clan_name'].iloc[0])
        icis = _extract_ici_matrix(group)
        n = len(icis)
        for i in range(0, n - context_length, context_length // 2):
            window = icis[i:i + context_length]
            if len(window) == context_length:
                windows.append(window)
                meta.append({'clan': clan, 'group': str(grp)})
    return windows, meta


# ---------------------------------------------------------------------------
# Shared window builders (v1/v3 integer tokens)
# ---------------------------------------------------------------------------

def build_windows(df, type_to_id, context_length=32):
    """Build sliding-window token sequences with targets (v1/v3 training).

    Returns:
        windows: list of token lists (each length context_length+1)
        clans: list of clan label strings
        groups: list of grpvar session IDs
    """
    windows = []
    clans = []
    groups = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        tokens = [type_to_id[t] for t in group['coda_type'].values.astype(int)]
        for i in range(0, len(tokens) - context_length, context_length // 2):
            chunk = tokens[i:i + context_length + 1]
            if len(chunk) < 3:
                continue
            if len(chunk) < context_length + 1:
                chunk = chunk + [0] * (context_length + 1 - len(chunk))
            windows.append(chunk[:context_length + 1])
            clans.append(clan)
            groups.append(grpvar)
    return windows, clans, groups


def build_input_windows(df, type_to_id, context_length=32):
    """Build input-only token windows for activation extraction (v1/v3).

    Returns:
        windows: list of token lists (each length context_length)
        clans: list of clan label strings
        groups: list of grpvar session IDs
    """
    windows = []
    clans = []
    groups = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        tokens = [type_to_id[t] for t in group['coda_type'].values.astype(int)]
        for i in range(0, len(tokens) - context_length, context_length // 2):
            chunk = tokens[i:i + context_length + 1]
            if len(chunk) < 3:
                continue
            if len(chunk) < context_length + 1:
                chunk = chunk + [0] * (context_length + 1 - len(chunk))
            windows.append(chunk[:context_length])
            clans.append(clan)
            groups.append(grpvar)
    return windows, clans, groups


def build_temporal_windows(df, context_length=32, type_to_id=None):
    """Build input windows with temporal metadata (v1/v3 temporal transfer).

    Returns:
        windows: list of token lists (each length context_length)
        meta: list of dicts with 'clan' and 'year' keys
    """
    if type_to_id is None:
        coda_types = sorted(df['coda_type'].unique())
        type_to_id = {t: i + 2 for i, t in enumerate(coda_types)}

    windows = []
    meta = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        year = int(group['year'].iloc[0]) if 'year' in group.columns else 0
        seq = [type_to_id.get(int(t), 0) for t in group['coda_type'].values]
        for i in range(0, len(seq) - context_length, context_length // 2):
            window = seq[i:i + context_length]
            if len(window) == context_length and all(w > 0 for w in window):
                windows.append(window)
                meta.append({'clan': clan, 'year': year})
    return windows, meta


def build_nclicks_windows(df, group_col, clan_col, context_length=32):
    """Build windows using nClicks as shared tokens (v1 cross-ocean).

    Returns:
        windows: list of token lists
        meta: list of dicts with 'clan' and 'group' keys
    """
    windows = []
    meta = []
    for grp, group in df.groupby(group_col):
        clan = str(group[clan_col].iloc[0])
        clicks = group['nClicks'].values
        seq = [int(c) + 1 for c in clicks if pd.notna(c) and 1 <= c <= 10]
        for i in range(0, len(seq) - context_length, context_length // 2):
            window = seq[i:i + context_length]
            if len(window) == context_length:
                windows.append(window)
                meta.append({'clan': clan, 'group': str(grp)})
    return windows, meta


# ---------------------------------------------------------------------------
# Dominica (shared across versions)
# ---------------------------------------------------------------------------

def load_dominica(root):
    """Load Dominica coda data for cross-ocean analysis."""
    df = pd.read_csv(root / "data" / "dominica" / "DominicaCodas.csv")
    df = df[df['Clan'].notna()].copy()
    df['clan_name'] = df['Clan'].astype(str)
    df['group'] = df['Date'].astype(str)
    return df


# ---------------------------------------------------------------------------
# ICI acoustic baseline (shared across versions)
# ---------------------------------------------------------------------------

def build_ici_features(df, context_length=32):
    """Build ICI acoustic feature windows (baseline for all versions).

    For each window: mean/std of ICI1-9 + mean/std of nclicks + duration = 22 features.

    Returns:
        features: numpy array of shape (N, 22)
        meta: list of dicts with 'clan', 'year', 'grpvar' keys
    """
    ici_cols = [f'ICI{i}' for i in range(1, 10)]

    features = []
    meta = []

    for grpvar, group in df.groupby('grpvar'):
        clan = str(group['clan_name'].iloc[0])
        year = int(group['year'].iloc[0]) if 'year' in group.columns else 0

        icis = group[ici_cols].values
        nclicks = group['nclicks'].values if 'nclicks' in group.columns else np.zeros(len(group))
        durations = group['duration'].values if 'duration' in group.columns else np.zeros(len(group))

        n_codas = len(group)
        for i in range(0, n_codas - context_length, context_length // 2):
            window_icis = icis[i:i + context_length]
            window_nclicks = nclicks[i:i + context_length]
            window_durations = durations[i:i + context_length]

            if len(window_icis) < context_length:
                continue

            with np.errstate(all='ignore'):
                mean_icis = np.nanmean(window_icis, axis=0)
                std_icis = np.nanstd(window_icis, axis=0)
                mean_nc = np.nanmean(window_nclicks)
                std_nc = np.nanstd(window_nclicks)
                mean_dur = np.nanmean(window_durations)
                std_dur = np.nanstd(window_durations)

            feat = np.concatenate([
                mean_icis, std_icis,
                [mean_nc, std_nc, mean_dur, std_dur]
            ])
            feat = np.nan_to_num(feat, nan=0.0)

            features.append(feat)
            meta.append({'clan': clan, 'year': year, 'grpvar': grpvar})

    return np.array(features) if features else np.empty((0, 22)), meta
