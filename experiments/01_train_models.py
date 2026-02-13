"""
Experiment 01: Train all three CodaLM variants.

V1: SimpleCodaLM on researcher-assigned coda types
V2: ICICodaLM on continuous ICI vectors
V3: SimpleCodaLM on learned K-means tokens

Output: checkpoints/{v1,v2,v3}/best.pt, results/01_train_models.json
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import SimpleCodaLM, train_codalm, train_ici_codalm, ICICodaLM
from src.data import (load_pacific, build_windows,
                      load_pacific_ici, build_ici_windows,
                      load_pacific_learned)
from src.utils import setup_logging, set_seed, get_device, NumpyEncoder

setup_logging()
logger = logging.getLogger(__name__)


def train_v1(device):
    """Train SimpleCodaLM on researcher-assigned coda types."""
    logger.info("=== V1: Researcher tokens ===")
    df, type_to_id, vocab_size = load_pacific(ROOT)
    windows, clans, groups = build_windows(df, type_to_id)
    logger.info(f"V1 data: {len(df)} codas, {len(windows)} windows, vocab={vocab_size}")

    tensor_data = torch.tensor(windows, dtype=torch.long)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = SimpleCodaLM(vocab_size=vocab_size, d_model=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_loss = float('inf')
    losses = []
    for epoch in range(30):
        model.train()
        epoch_loss, n_b = 0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_b += 1
        scheduler.step()
        avg = epoch_loss / max(n_b, 1)
        losses.append(avg)
        if avg < best_loss:
            best_loss = avg
            ckpt_dir = ROOT / "checkpoints" / "v1"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab_size': vocab_size,
                'type_to_id': type_to_id,
                'loss': best_loss,
                'epoch': epoch,
            }, str(ckpt_dir / "best.pt"))
        if epoch % 10 == 0:
            logger.info(f"  V1 epoch {epoch}: loss={avg:.4f}")

    logger.info(f"V1 trained: {n_params:,} params, loss={best_loss:.4f}")
    return {
        'n_params': n_params, 'vocab_size': vocab_size,
        'n_windows': len(windows), 'best_loss': float(best_loss),
        'losses': [float(l) for l in losses],
    }


def train_v2(device):
    """Train ICICodaLM on continuous ICI vectors."""
    logger.info("\n=== V2: Continuous ICI ===")
    df = load_pacific_ici(ROOT)
    windows, clans = build_ici_windows(df)
    logger.info(f"V2 data: {len(df)} codas, {len(windows)} windows, d_input=9")

    tensor_data = torch.tensor(np.array(windows), dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = ICICodaLM(d_input=9, d_model=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_loss = float('inf')
    losses = []
    for epoch in range(30):
        model.train()
        epoch_loss, n_b = 0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            x = batch[:, :-1, :]
            y = batch[:, 1:, :]
            preds = model(x)
            loss = F.mse_loss(preds, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_b += 1
        scheduler.step()
        avg = epoch_loss / max(n_b, 1)
        losses.append(avg)
        if avg < best_loss:
            best_loss = avg
            ckpt_dir = ROOT / "checkpoints" / "v2"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'd_input': 9,
                'loss': best_loss,
                'epoch': epoch,
            }, str(ckpt_dir / "best.pt"))
        if epoch % 10 == 0:
            logger.info(f"  V2 epoch {epoch}: loss={avg:.6f}")

    logger.info(f"V2 trained: {n_params:,} params, loss={best_loss:.6f}")
    return {
        'n_params': n_params, 'd_input': 9,
        'n_windows': len(windows), 'best_loss': float(best_loss),
        'losses': [float(l) for l in losses],
    }


def train_v3(device):
    """Train SimpleCodaLM on learned K-means tokens."""
    logger.info("\n=== V3: Learned K-means tokens ===")
    df, type_to_id, vocab_size, kmeans = load_pacific_learned(ROOT)
    windows, clans, groups = build_windows(df, type_to_id)
    logger.info(f"V3 data: {len(df)} codas, {len(windows)} windows, "
                f"vocab={vocab_size} ({kmeans.n_clusters} clusters)")

    tensor_data = torch.tensor(windows, dtype=torch.long)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = SimpleCodaLM(vocab_size=vocab_size, d_model=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

    best_loss = float('inf')
    losses = []
    for epoch in range(30):
        model.train()
        epoch_loss, n_b = 0, 0
        for (batch,) in loader:
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_b += 1
        scheduler.step()
        avg = epoch_loss / max(n_b, 1)
        losses.append(avg)
        if avg < best_loss:
            best_loss = avg
            ckpt_dir = ROOT / "checkpoints" / "v3"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'vocab_size': vocab_size,
                'type_to_id': type_to_id,
                'loss': best_loss,
                'epoch': epoch,
                'n_clusters': kmeans.n_clusters,
                'kmeans_centroids': kmeans.cluster_centers_.tolist(),
            }, str(ckpt_dir / "best.pt"))
        if epoch % 10 == 0:
            logger.info(f"  V3 epoch {epoch}: loss={avg:.4f}")

    logger.info(f"V3 trained: {n_params:,} params, loss={best_loss:.4f}")
    return {
        'n_params': n_params, 'vocab_size': vocab_size,
        'n_clusters': kmeans.n_clusters,
        'n_windows': len(windows), 'best_loss': float(best_loss),
        'losses': [float(l) for l in losses],
    }


def main():
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    v1_results = train_v1(device)
    set_seed(42)
    v2_results = train_v2(device)
    set_seed(42)
    v3_results = train_v3(device)

    results = {'v1': v1_results, 'v2': v2_results, 'v3': v3_results}
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "01_train_models.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    logger.info(f"\nAll models trained. Results saved to results/01_train_models.json")
    logger.info(f"  V1: loss={v1_results['best_loss']:.4f}")
    logger.info(f"  V2: loss={v2_results['best_loss']:.6f}")
    logger.info(f"  V3: loss={v3_results['best_loss']:.4f}")


if __name__ == "__main__":
    main()
