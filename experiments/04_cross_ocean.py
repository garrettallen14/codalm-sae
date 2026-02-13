"""
Experiment 04: Pacific -> Dominica cross-ocean transfer (Section 4.3).

V1: nClicks shared vocabulary
V2: ICI vectors directly (same physical measurement)
V3: Pacific K-means applied to Dominica ICI vectors

Output: results/04_cross_ocean.json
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
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import (SimpleCodaLM, train_codalm, extract_last_hidden,
                       train_ici_codalm, extract_last_hidden_ici)
from src.sae import train_sae, extract_sae_features, extract_sae_features_ici
from src.data import (load_pacific_nclicks, load_dominica, build_nclicks_windows,
                      load_pacific_ici, build_ici_windows, build_ici_input_windows,
                      load_dominica_ici, build_dominica_ici_windows,
                      load_pacific_learned, apply_ici_tokenizer,
                      build_input_windows, build_windows, D_INPUT)
from src.utils import setup_logging, set_seed, get_device, NumpyEncoder

setup_logging()
logger = logging.getLogger(__name__)


def evaluate_dominica(X_pac, pac_meta, X_dom, dom_meta):
    """Evaluate Dominica 2-clan classification using Pacific-trained features.

    Uses StratifiedGroupKFold to prevent session leakage from overlapping windows.
    """
    pac_clans = sorted(set(m['clan'] for m in pac_meta))
    y_pac = np.array([pac_clans.index(m['clan']) for m in pac_meta])
    pac_groups = np.array([m.get('group', str(i)) for i, m in enumerate(pac_meta)])

    dom_clans = sorted(set(m['clan'] for m in dom_meta))
    y_dom = np.array([dom_clans.index(m['clan']) for m in dom_meta])
    dom_groups = np.array([m.get('group', str(i)) for i, m in enumerate(dom_meta)])

    pipe = Pipeline([('scaler', StandardScaler()),
                     ('clf', LogisticRegression(max_iter=1000, random_state=42))])

    # Pacific CV (group-aware)
    pac_cv = StratifiedGroupKFold(n_splits=5)
    pac_scores = cross_val_score(pipe, np.nan_to_num(X_pac), y_pac, cv=pac_cv, groups=pac_groups)
    pac_bal = cross_val_score(pipe, np.nan_to_num(X_pac), y_pac, cv=pac_cv, groups=pac_groups,
                              scoring='balanced_accuracy')

    # Dominica CV (group-aware)
    dom_cv = StratifiedGroupKFold(n_splits=5)
    dom_scores = cross_val_score(pipe, np.nan_to_num(X_dom), y_dom, cv=dom_cv, groups=dom_groups)
    dom_bal = cross_val_score(pipe, np.nan_to_num(X_dom), y_dom, cv=dom_cv, groups=dom_groups,
                              scoring='balanced_accuracy')

    dom_counts = Counter(y_dom.tolist())
    majority = max(dom_counts.values()) / len(y_dom)

    return {
        'pac_accuracy_mean': float(pac_scores.mean()),
        'pac_balanced_mean': float(pac_bal.mean()),
        'dom_accuracy_mean': float(dom_scores.mean()),
        'dom_accuracy_std': float(dom_scores.std()),
        'dom_balanced_mean': float(dom_bal.mean()),
        'dom_balanced_std': float(dom_bal.std()),
        'dom_majority_baseline': float(majority),
        'dom_clan_names': dom_clans,
        'pac_windows': len(X_pac),
        'dom_windows': len(X_dom),
    }


def cross_ocean_v1(device):
    """V1: nClicks shared vocabulary."""
    logger.info("=== V1: nClicks transfer ===")
    pac_df = load_pacific_nclicks(ROOT)
    dom_df = load_dominica(ROOT)

    vocab_size = 12  # nClicks 1-10 -> tokens 2-11, 0=pad, 1=unk
    pac_w, pac_m = build_nclicks_windows(pac_df, 'grpvar', 'clan_name')
    dom_w, dom_m = build_nclicks_windows(dom_df, 'group', 'clan_name')
    logger.info(f"  Pacific={len(pac_w)}, Dominica={len(dom_w)} windows")

    # Train token CodaLM on Pacific
    pac_w_target = [w + [0] for w in pac_w]
    tensor_data = torch.tensor(pac_w_target, dtype=torch.long)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = SimpleCodaLM(vocab_size=vocab_size, d_model=128).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    for epoch in range(30):
        model.train()
        for (batch,) in loader:
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    model.eval()

    # Extract features
    all_hidden = []
    tensor_pac = torch.tensor(pac_w, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, len(tensor_pac), 64):
            batch = tensor_pac[start:start+64].to(device)
            _, h = model(batch, return_hidden=True)
            all_hidden.append(h[:, -1, :].cpu())
    all_hidden = torch.cat(all_hidden, dim=0)

    sae, X_pac = train_sae(all_hidden, device=device)
    X_dom = extract_sae_features(dom_w, model, sae, device)

    pac_meta = [{'clan': m['clan']} for m in pac_m]
    dom_meta = [{'clan': m['clan']} for m in dom_m]

    result = evaluate_dominica(X_pac, pac_meta, X_dom, dom_meta)
    result['transfer_method'] = 'nclicks'
    logger.info(f"  Dominica balanced: {result['dom_balanced_mean']*100:.1f}%")
    return result


def cross_ocean_v2(device):
    """V2: ICI vectors directly."""
    logger.info("\n=== V2: ICI vector transfer ===")
    pac_df = load_pacific_ici(ROOT)
    dom_df = load_dominica_ici(ROOT)

    if dom_df is None:
        logger.info("  Dominica lacks ICI columns, skipping v2")
        return None

    pac_windows, pac_clans = build_ici_windows(pac_df)
    pac_input_windows, pac_input_clans, pac_input_groups = build_ici_input_windows(pac_df)
    dom_windows, dom_meta = build_dominica_ici_windows(dom_df)
    logger.info(f"  Pacific={len(pac_windows)}, Dominica={len(dom_windows)} windows")

    if len(dom_windows) < 10:
        logger.info("  Too few Dominica windows, skipping v2")
        return None

    model, train_loss = train_ici_codalm(pac_windows, device)
    all_hidden = extract_last_hidden_ici(model, pac_input_windows, device)
    sae, X_pac = train_sae(all_hidden, device=device)
    X_dom = extract_sae_features_ici(dom_windows, model, sae, device)

    pac_meta = [{'clan': c, 'group': g} for c, g in zip(pac_input_clans, pac_input_groups)]

    result = evaluate_dominica(X_pac, pac_meta, X_dom, dom_meta)
    result['transfer_method'] = 'ici_vectors'
    logger.info(f"  Dominica balanced: {result['dom_balanced_mean']*100:.1f}%")
    return result


def cross_ocean_v3(device):
    """V3: Pacific K-means applied to Dominica."""
    logger.info("\n=== V3: K-means transfer ===")
    pac_df, type_to_id, vocab_size, kmeans = load_pacific_learned(ROOT)

    dom_df = load_dominica(ROOT)
    dom_df = dom_df[dom_df['ICI1'].notna()].copy()
    dom_df = apply_ici_tokenizer(dom_df, kmeans)
    dom_df['grpvar'] = dom_df['group']

    pac_windows, pac_clans, pac_groups = build_input_windows(pac_df, type_to_id)
    dom_windows, dom_clans, dom_groups = build_input_windows(dom_df, type_to_id)
    logger.info(f"  Pacific={len(pac_windows)}, Dominica={len(dom_windows)} windows")

    # Train CodaLM on Pacific
    pac_train_windows, _, _ = build_windows(pac_df, type_to_id)
    model, train_loss = train_codalm(pac_train_windows, vocab_size, device)

    all_hidden = extract_last_hidden(model, pac_windows, device)
    sae, X_pac = train_sae(all_hidden, device=device)
    X_dom = extract_sae_features(dom_windows, model, sae, device)

    pac_meta = [{'clan': c, 'group': g} for c, g in zip(pac_clans, pac_groups)]
    dom_meta = [{'clan': c, 'group': g} for c, g in zip(dom_clans, dom_groups)]

    result = evaluate_dominica(X_pac, pac_meta, X_dom, dom_meta)
    result['transfer_method'] = 'kmeans'
    logger.info(f"  Dominica balanced: {result['dom_balanced_mean']*100:.1f}%")
    return result


def main():
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    results = {}
    results['v1'] = cross_ocean_v1(device)
    set_seed(42)
    results['v2'] = cross_ocean_v2(device)
    set_seed(42)
    results['v3'] = cross_ocean_v3(device)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "04_cross_ocean.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nResults saved to results/04_cross_ocean.json")
    for v in ['v1', 'v2', 'v3']:
        if results[v]:
            logger.info(f"  {v.upper()}: Dominica balanced={results[v]['dom_balanced_mean']*100:.1f}%")


if __name__ == "__main__":
    main()
