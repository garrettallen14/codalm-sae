"""
Experiment 06: Controls — null model + shuffle + ablation (Section 4.5).

For each version:
  - Null model: shuffle clan labels at session level, verify accuracy drops to chance.
  - Shuffle test: randomize coda order within sessions, retrain, check invariance.
  - Ablation: zero clan-specific features, measure accuracy drop. Progressive curve.

Output: results/06_controls.json
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import (load_checkpoint, extract_activations, SimpleCodaLM,
                       load_ici_checkpoint, extract_activations_ici, ICICodaLM)
from src.sae import train_sae
from src.data import (load_pacific, build_input_windows,
                      load_pacific_ici, build_ici_input_windows, build_ici_windows,
                      load_pacific_learned, build_windows)
from src.utils import (setup_logging, set_seed, get_device, NumpyEncoder,
                       classify_cv, compute_clan_specificity)

setup_logging()
logger = logging.getLogger(__name__)

CONTEXT_LENGTH = 32


def run_null_model(features, real_labels, groups_arr, n_clans):
    """Shuffle clan labels at session level, check accuracy drops."""
    cv = StratifiedGroupKFold(n_splits=5)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    real_scores = cross_val_score(clf, features, real_labels, cv=cv, groups=groups_arr)
    real_acc = real_scores.mean()

    unique_groups = np.unique(groups_arr)
    shuffled_accs = []
    for trial in range(5):
        rng = np.random.RandomState(42 + trial)
        session_clans = {}
        for g in unique_groups:
            mask = groups_arr == g
            session_clans[g] = real_labels[mask][0]
        session_labels = np.array([session_clans[g] for g in unique_groups])
        rng.shuffle(session_labels)
        shuffled_map = {g: l for g, l in zip(unique_groups, session_labels)}
        shuffled_labels = np.array([shuffled_map[g] for g in groups_arr])

        clf_s = LogisticRegression(max_iter=1000, random_state=42 + trial)
        shuf_scores = cross_val_score(clf_s, features, shuffled_labels, cv=cv, groups=groups_arr)
        shuffled_accs.append(shuf_scores.mean())

    return {
        'real_accuracy': float(real_acc),
        'shuffled_accuracy': float(np.mean(shuffled_accs)),
        'shuffled_std': float(np.std(shuffled_accs)),
        'shuffled_per_trial': [float(x) for x in shuffled_accs],
        'chance_level': float(1.0 / n_clans),
    }


def run_shuffle_test_token(df, type_to_id, vocab_size, device, version):
    """Shuffle coda order within sessions, retrain, compare accuracy (v1/v3)."""
    logger.info(f"  [{version}] Shuffle test...")

    # Build sequences
    sequences = []
    for grpvar, group in df.groupby('grpvar'):
        clan = group['clan_name'].iloc[0]
        tokens = [type_to_id[t] for t in group['coda_type'].values.astype(int)]
        sequences.append((tokens, clan, grpvar))

    def seqs_to_windows(seqs):
        windows, clans, groups = [], [], []
        for seq, clan, grpvar in seqs:
            if len(seq) < 2:
                continue
            for i in range(0, len(seq) - CONTEXT_LENGTH, CONTEXT_LENGTH // 2):
                chunk = seq[i:i + CONTEXT_LENGTH + 1]
                if len(chunk) < 3:
                    continue
                if len(chunk) < CONTEXT_LENGTH + 1:
                    chunk = chunk + [0] * (CONTEXT_LENGTH + 1 - len(chunk))
                windows.append(chunk[:CONTEXT_LENGTH + 1])
                clans.append(clan)
                groups.append(grpvar)
        return windows, clans, groups

    def train_and_classify(windows, clans, groups):
        tensor_data = torch.tensor(windows, dtype=torch.long)
        loader = DataLoader(TensorDataset(tensor_data), batch_size=64, shuffle=True,
                            drop_last=len(windows) > 64)
        model = SimpleCodaLM(vocab_size=vocab_size, d_model=128).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
        best_loss = float('inf')
        for epoch in range(30):
            model.train()
            el, nb = 0, 0
            for (batch,) in loader:
                batch = batch.to(device)
                x, y = batch[:, :-1], batch[:, 1:]
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                el += loss.item()
                nb += 1
            scheduler.step()
            avg = el / max(nb, 1)
            if avg < best_loss:
                best_loss = avg
        model.eval()

        input_windows = [w[:CONTEXT_LENGTH] for w in windows]
        activations = extract_activations(model, input_windows, device=device)
        sae, features = train_sae(activations, device=device)

        clan_names = sorted(set(clans))
        labels = np.array([clan_names.index(c) for c in clans])
        groups_arr = np.array(groups)
        X = np.nan_to_num(StandardScaler().fit_transform(features))
        clf = LogisticRegression(max_iter=1000, random_state=42)
        cv = StratifiedGroupKFold(n_splits=5)
        scores = cross_val_score(clf, X, labels, cv=cv, groups=groups_arr)
        return float(scores.mean()), float(best_loss)

    # Original
    set_seed(42)
    orig_w, orig_c, orig_g = seqs_to_windows(sequences)
    orig_acc, orig_loss = train_and_classify(orig_w, orig_c, orig_g)

    # Shuffled
    set_seed(42)
    rng = np.random.RandomState(42)
    shuf_seqs = []
    for tokens, clan, grpvar in sequences:
        shuffled = list(tokens)
        rng.shuffle(shuffled)
        shuf_seqs.append((shuffled, clan, grpvar))
    shuf_w, shuf_c, shuf_g = seqs_to_windows(shuf_seqs)
    shuf_acc, shuf_loss = train_and_classify(shuf_w, shuf_c, shuf_g)

    logger.info(f"  [{version}] Original: {orig_acc:.3f}, Shuffled: {shuf_acc:.3f}, diff={orig_acc-shuf_acc:+.3f}")
    return {
        'original_accuracy': orig_acc,
        'shuffled_accuracy': shuf_acc,
        'difference': float(orig_acc - shuf_acc),
        'original_loss': orig_loss,
        'shuffled_loss': shuf_loss,
    }


def run_ablation(features, y, groups_arr, clan_names):
    """Ablation: zero clan-specific features + progressive ablation curve."""
    baseline_acc, _ = classify_cv(features, y, groups=groups_arr)

    cs = compute_clan_specificity(features, y, clan_names)
    all_specific = cs['all_specific_indices']
    n_specific = cs['n_specific']

    # Ablate all clan-specific
    ablated_all = features.copy()
    ablated_all[:, all_specific] = 0
    all_ablated_acc, _ = classify_cv(ablated_all, y, groups=groups_arr)

    # Progressive ablation
    alive_mask = features.max(axis=0) > 0
    alive_idx = np.where(alive_mask)[0]
    mi = mutual_info_classif(features[:, alive_idx], y, random_state=42)
    ranked_idx = alive_idx[np.argsort(-mi)]

    progressive = []
    for n_ablate in [0, 10, 25, 50, 100, 150, 200, 300]:
        if n_ablate == 0:
            acc, _ = classify_cv(features, y, groups=groups_arr)
        elif n_ablate <= len(ranked_idx):
            ablated = features.copy()
            ablated[:, ranked_idx[:n_ablate]] = 0
            acc, _ = classify_cv(ablated, y, groups=groups_arr)
        else:
            continue
        progressive.append({'n_ablated': n_ablate, 'accuracy': round(acc, 4)})

    return {
        'baseline_accuracy': float(baseline_acc),
        'n_clan_specific_features': n_specific,
        'all_ablated_accuracy': float(all_ablated_acc),
        'all_ablated_drop': float(baseline_acc - all_ablated_acc),
        'progressive_ablation': progressive,
    }


def main():
    device = get_device()
    logger.info(f"Device: {device}")

    results = {}

    # === V1 ===
    logger.info("=== V1 Controls ===")
    set_seed(42)
    df_v1, tid_v1, vocab_v1 = load_pacific(ROOT)
    win_v1, clans_v1, grp_v1 = build_input_windows(df_v1, tid_v1)
    cn = sorted(set(clans_v1))
    cm = {c: i for i, c in enumerate(cn)}
    y_v1 = np.array([cm[c] for c in clans_v1])
    ga_v1 = np.array(grp_v1)

    model_v1, _ = load_checkpoint(ROOT / "checkpoints" / "v1" / "best.pt")
    acts_v1 = extract_activations(model_v1, win_v1)
    sae_v1, feat_v1 = train_sae(acts_v1)

    results['v1'] = {
        'null_model': run_null_model(feat_v1, y_v1, ga_v1, len(cn)),
        'shuffle_test': run_shuffle_test_token(df_v1, tid_v1, vocab_v1, device, 'v1'),
        'ablation': run_ablation(feat_v1, y_v1, ga_v1, cn),
    }

    # === V2 ===
    logger.info("\n=== V2 Controls ===")
    set_seed(42)
    df_v2 = load_pacific_ici(ROOT)
    win_v2, clans_v2, grp_v2 = build_ici_input_windows(df_v2)
    y_v2 = np.array([cm[c] for c in clans_v2])
    ga_v2 = np.array(grp_v2)

    model_v2, _ = load_ici_checkpoint(ROOT / "checkpoints" / "v2" / "best.pt")
    acts_v2 = extract_activations_ici(model_v2, win_v2)
    sae_v2, feat_v2 = train_sae(acts_v2)

    null_v2 = run_null_model(feat_v2, y_v2, ga_v2, len(cn))
    ablation_v2 = run_ablation(feat_v2, y_v2, ga_v2, cn)

    # V2 shuffle test is different (ICI windows, not token windows)
    # For v2 shuffle is less meaningful since ICI vectors within a session
    # don't have the same "sequence" semantics. We skip and note this.
    results['v2'] = {
        'null_model': null_v2,
        'shuffle_test': {'note': 'Skipped for v2 — ICI vectors lack sequence semantics comparable to tokens'},
        'ablation': ablation_v2,
    }

    # === V3 ===
    logger.info("\n=== V3 Controls ===")
    set_seed(42)
    df_v3, tid_v3, vocab_v3, kmeans = load_pacific_learned(ROOT)
    win_v3, clans_v3, grp_v3 = build_input_windows(df_v3, tid_v3)
    y_v3 = np.array([cm[c] for c in clans_v3])
    ga_v3 = np.array(grp_v3)

    model_v3, _ = load_checkpoint(ROOT / "checkpoints" / "v3" / "best.pt")
    acts_v3 = extract_activations(model_v3, win_v3)
    sae_v3, feat_v3 = train_sae(acts_v3)

    results['v3'] = {
        'null_model': run_null_model(feat_v3, y_v3, ga_v3, len(cn)),
        'shuffle_test': run_shuffle_test_token(df_v3, tid_v3, vocab_v3, device, 'v3'),
        'ablation': run_ablation(feat_v3, y_v3, ga_v3, cn),
    }

    # Save
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "06_controls.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nResults saved to results/06_controls.json")
    for v in ['v1', 'v2', 'v3']:
        nm = results[v]['null_model']
        logger.info(f"  {v.upper()}: null={nm['shuffled_accuracy']*100:.1f}% (chance={nm['chance_level']*100:.1f}%)")


if __name__ == "__main__":
    main()
