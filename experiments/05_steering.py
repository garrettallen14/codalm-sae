"""
Experiment 05: Causal steering (Section 4.4).

V1/V3: Token-based validation — inject decoder direction, check if argmax
  predictions shift toward target clan's preferred coda types.
V2: Classifier-based validation — inject decoder direction, extract SAE
  features from steered hidden states, classify with reference LogReg.

Build 7x7 steering matrix for each version.

Output: results/05_steering.json
"""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import (load_checkpoint, extract_activations,
                       load_ici_checkpoint, extract_activations_ici)
from src.sae import train_sae
from src.data import (load_pacific, build_input_windows,
                      load_pacific_ici, build_ici_input_windows,
                      load_pacific_learned)
from src.utils import setup_logging, set_seed, NumpyEncoder, get_device

setup_logging()
logger = logging.getLogger(__name__)

ALPHA = 5.0


def find_clan_top_features(features, y, clan_names):
    """Find the most selective SAE feature per clan."""
    clan_top = {}
    for ci, cname in enumerate(clan_names):
        mask = (y == ci)
        clan_mean = features[mask].mean(axis=0)
        other_mean = features[~mask].mean(axis=0)
        diff = clan_mean - other_mean
        top_feat = int(np.argmax(diff))
        selectivity = clan_mean[top_feat] / (clan_mean[top_feat] + other_mean[top_feat] + 1e-8)
        clan_top[cname] = {'feature_idx': top_feat, 'selectivity': float(selectivity)}
    return clan_top


def steer_v1_v3(version, model, sae, features, windows, clans_list, clan_names, y,
                type_to_id, clan_type_dist, device):
    """Token-based steering for v1 and v3."""
    logger.info(f"\n=== {version.upper()}: Token-based steering ===")

    clan_top = find_clan_top_features(features, y, clan_names)
    for cname, info in clan_top.items():
        logger.info(f"  {cname}: F{info['feature_idx']} (sel={info['selectivity']:.3f})")

    matrix = np.zeros((len(clan_names), len(clan_names)))

    for src_ci, src_clan in enumerate(clan_names):
        src_wins = [w for w, c in zip(windows, clans_list) if c == src_clan][:20]
        if not src_wins:
            continue
        src_x = torch.tensor(src_wins, dtype=torch.long)

        for tgt_ci, tgt_clan in enumerate(clan_names):
            fi = clan_top[tgt_clan]['feature_idx']
            decoder_dir = sae.get_decoder_direction(fi).detach()

            with torch.no_grad():
                logits = model.forward_with_steering(
                    src_x, steering_vector=decoder_dir,
                    steering_layer=1, alpha=ALPHA)
                top_preds = torch.argmax(F.softmax(logits[:, -1, :], dim=-1), dim=-1)

            target_types = set()
            if tgt_clan in clan_type_dist:
                sorted_types = sorted(clan_type_dist[tgt_clan].items(), key=lambda x: -x[1])
                for t, freq in sorted_types[:5]:
                    if t in type_to_id:
                        target_types.add(type_to_id[t])

            n_target = sum(1 for t in top_preds.numpy() if t in target_types)
            matrix[src_ci, tgt_ci] = n_target / len(top_preds) * 100

    n_100 = sum(1 for i in range(len(clan_names)) if matrix[i, i] >= 99.5)
    is_degenerate, attractors = check_degeneracy(matrix, clan_names)
    n_effective = 0 if is_degenerate else n_100

    if is_degenerate:
        logger.info(f"  DEGENERATE: attractors={attractors}, all steering collapses to these clans")
        logger.info(f"  Raw diagonal @100%: {n_100}/7, Effective: 0/7")
    else:
        logger.info(f"  Clans @100% self-steering: {n_100}/{len(clan_names)}")

    return {
        'clan_top_features': clan_top,
        'steering_matrix': matrix.tolist(),
        'clan_names': clan_names,
        'alpha': ALPHA,
        'n_clans_100pct': n_100,
        'n_clans_effective': n_effective,
        'is_degenerate': is_degenerate,
        'attractor_clans': attractors,
        'method': 'token_argmax',
    }


def check_degeneracy(matrix, clan_names, threshold=0.80):
    """Check if steering matrix is degenerate.

    Degenerate = any single column captures >threshold of total mass across all rows.
    This means steering just pushes everything to one attractor class,
    and any 100% diagonal is coincidental, not genuine clan-specific steering.

    Returns:
        is_degenerate: bool
        attractor_clans: list of clan names that are attractors
    """
    n = len(clan_names)
    col_sums = matrix.sum(axis=0)
    total_possible = n * 100.0  # each row sums to ~100%
    attractors = []
    for j in range(n):
        if col_sums[j] / total_possible > threshold:
            attractors.append(clan_names[j])
    return len(attractors) > 0, attractors


def steer_v2(model, sae, features, windows, clans_list, clan_names, y, device):
    """Classifier-based steering for v2."""
    logger.info(f"\n=== V2: Classifier-based steering ===")

    clan_top = find_clan_top_features(features, y, clan_names)
    for cname, info in clan_top.items():
        logger.info(f"  {cname}: F{info['feature_idx']} (sel={info['selectivity']:.3f})")

    # Train reference classifier
    scaler = StandardScaler()
    X_scaled = np.nan_to_num(scaler.fit_transform(features))
    ref_clf = LogisticRegression(max_iter=1000, random_state=42)
    ref_clf.fit(X_scaled, y)

    windows_np = np.array(windows)
    matrix = np.zeros((len(clan_names), len(clan_names)))

    for src_ci, src_clan in enumerate(clan_names):
        src_mask = np.array([c == src_clan for c in clans_list])
        src_wins = windows_np[src_mask][:20]
        if len(src_wins) == 0:
            continue
        src_x = torch.tensor(src_wins, dtype=torch.float32)

        for tgt_ci, tgt_clan in enumerate(clan_names):
            fi = clan_top[tgt_clan]['feature_idx']
            decoder_dir = sae.get_decoder_direction(fi).detach()

            with torch.no_grad():
                _, h_steered = model.forward_with_steering_hidden(
                    src_x, steering_vector=decoder_dir,
                    steering_layer=1, alpha=ALPHA)
                h_last = h_steered[:, -1, :].cpu()
                _, z_steered, _ = sae(h_last)
                z_np = z_steered.numpy()

            z_scaled = np.nan_to_num(scaler.transform(z_np))
            preds = ref_clf.predict(z_scaled)
            matrix[src_ci, tgt_ci] = (preds == tgt_ci).sum() / len(preds) * 100

    n_100 = sum(1 for i in range(len(clan_names)) if matrix[i, i] >= 99.5)
    is_degenerate, attractors = check_degeneracy(matrix, clan_names)
    n_effective = 0 if is_degenerate else n_100

    if is_degenerate:
        logger.info(f"  DEGENERATE: attractors={attractors}, all steering collapses to these clans")
        logger.info(f"  Raw diagonal @100%: {n_100}/7, Effective: 0/7")
    else:
        logger.info(f"  Clans @100% self-steering: {n_100}/{len(clan_names)}")

    return {
        'clan_top_features': clan_top,
        'steering_matrix': matrix.tolist(),
        'clan_names': clan_names,
        'alpha': ALPHA,
        'n_clans_100pct': n_100,
        'n_clans_effective': n_effective,
        'is_degenerate': is_degenerate,
        'attractor_clans': attractors,
        'method': 'classifier',
    }


def main():
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    results = {}

    # === V1 ===
    df_v1, type_to_id_v1, vocab_v1 = load_pacific(ROOT)
    windows_v1, clans_v1, _ = build_input_windows(df_v1, type_to_id_v1)
    clan_names = sorted(set(clans_v1))
    y_v1 = np.array([clan_names.index(c) for c in clans_v1])

    model_v1, _ = load_checkpoint(ROOT / "checkpoints" / "v1" / "best.pt")
    acts_v1 = extract_activations(model_v1, windows_v1)
    sae_v1, feat_v1 = train_sae(acts_v1)

    clan_type_dist_v1 = {}
    for clan in clan_names:
        mask = df_v1['clan_name'] == clan
        counts = Counter(df_v1[mask]['coda_type'].values.astype(int))
        total = sum(counts.values())
        clan_type_dist_v1[clan] = {t: c / total for t, c in counts.items()}

    results['v1'] = steer_v1_v3('v1', model_v1, sae_v1, feat_v1, windows_v1, clans_v1,
                                 clan_names, y_v1, type_to_id_v1, clan_type_dist_v1, device)

    # === V2 ===
    set_seed(42)
    df_v2 = load_pacific_ici(ROOT)
    windows_v2, clans_v2, _ = build_ici_input_windows(df_v2)
    y_v2 = np.array([clan_names.index(c) for c in clans_v2])

    model_v2, _ = load_ici_checkpoint(ROOT / "checkpoints" / "v2" / "best.pt")
    acts_v2 = extract_activations_ici(model_v2, windows_v2)
    sae_v2, feat_v2 = train_sae(acts_v2)

    results['v2'] = steer_v2(model_v2, sae_v2, feat_v2, windows_v2, clans_v2,
                              clan_names, y_v2, device)

    # === V3 ===
    set_seed(42)
    df_v3, type_to_id_v3, vocab_v3, kmeans = load_pacific_learned(ROOT)
    windows_v3, clans_v3, _ = build_input_windows(df_v3, type_to_id_v3)
    y_v3 = np.array([clan_names.index(c) for c in clans_v3])

    model_v3, _ = load_checkpoint(ROOT / "checkpoints" / "v3" / "best.pt")
    acts_v3 = extract_activations(model_v3, windows_v3)
    sae_v3, feat_v3 = train_sae(acts_v3)

    clan_type_dist_v3 = {}
    for clan in clan_names:
        mask = df_v3['clan_name'] == clan
        counts = Counter(df_v3[mask]['coda_type'].values.astype(int))
        total = sum(counts.values())
        clan_type_dist_v3[clan] = {t: c / total for t, c in counts.items()}

    results['v3'] = steer_v1_v3('v3', model_v3, sae_v3, feat_v3, windows_v3, clans_v3,
                                 clan_names, y_v3, type_to_id_v3, clan_type_dist_v3, device)

    # Save
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "05_steering.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nResults saved to results/05_steering.json")
    for v in ['v1', 'v2', 'v3']:
        logger.info(f"  {v.upper()}: {results[v]['n_clans_100pct']}/7 clans @100%")


if __name__ == "__main__":
    main()
