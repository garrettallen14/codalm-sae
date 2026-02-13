"""
TopKSAE: Top-K sparse autoencoder for decomposing CodaLM activations.

d_input=128, d_hidden=512, k=12 (default configuration).
Decoder columns normalized to unit norm.

Shared across v1, v2, and v3 — identical architecture.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class TopKSAE(nn.Module):
    def __init__(self, d_input, d_hidden, k=16):
        super().__init__()
        self.d_input = d_input
        self.d_hidden = d_hidden
        self.k = k

        self.W_enc = nn.Parameter(torch.empty(d_hidden, d_input))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.W_dec = nn.Parameter(torch.empty(d_input, d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(d_input))

        nn.init.kaiming_uniform_(self.W_enc)
        self.W_dec.data = self.W_enc.data.T.clone()

        with torch.no_grad():
            norms = self.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.W_dec.data /= norms

    def encode(self, x):
        x_c = x - self.b_dec
        pre_act = x_c @ self.W_enc.T + self.b_enc
        topk_vals, topk_idx = torch.topk(pre_act, self.k, dim=-1)
        z = torch.zeros_like(pre_act)
        z.scatter_(-1, topk_idx, F.relu(topk_vals))
        return z

    def forward(self, x):
        z = self.encode(x)
        x_hat = z @ self.W_dec.T + self.b_dec
        loss = F.mse_loss(x_hat, x)
        return x_hat, z, loss

    def get_decoder_direction(self, feature_idx):
        return self.W_dec[:, feature_idx]


def train_sae(activations, d_hidden=512, k=12, epochs=50, lr=1e-3, device=None):
    """Train a TopK SAE on activation vectors.

    Args:
        activations: Tensor of shape (N, d_input)
        d_hidden: hidden dimension
        k: top-k sparsity
        epochs: training epochs
        lr: learning rate
        device: torch device

    Returns:
        sae: Trained TopKSAE in eval mode (on CPU)
        features: numpy array of shape (N, d_hidden)
    """
    if device is None:
        device = torch.device("cpu")
    d_input = activations.shape[1]

    sae = TopKSAE(d_input=d_input, d_hidden=d_hidden, k=k).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(activations), batch_size=256, shuffle=True)

    for epoch in range(epochs):
        for (batch,) in loader:
            x_hat, z, loss = sae(batch.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                norms = sae.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8)
                sae.W_dec.data /= norms

    sae.eval()
    with torch.no_grad():
        _, features, _ = sae(activations.to(device))
    features = features.cpu().numpy()
    sae = sae.cpu()
    return sae, features


def extract_sae_features(windows, model, sae, device):
    """Extract SAE features from integer token windows (v1/v3).

    Uses last-position hidden states. SAE assumed on CPU.

    Returns:
        features: numpy array of shape (N, d_hidden)
    """
    tensor_windows = torch.tensor(windows, dtype=torch.long)
    dataset = TensorDataset(tensor_windows)
    model.eval()
    sae.eval()
    all_features = []
    with torch.no_grad():
        for (batch,) in DataLoader(dataset, batch_size=64, shuffle=False):
            _, h = model(batch.to(device), return_hidden=True)
            h = h[:, -1, :].cpu()
            _, z, _ = sae(h)
            all_features.append(z)
    return torch.cat(all_features, dim=0).numpy()


def extract_sae_features_ici(windows, model, sae, device):
    """Extract SAE features from ICI float windows (v2).

    Uses last-position hidden states. SAE assumed on CPU.

    Args:
        windows: list of np.ndarray, each (context_length, d_input)
        model: ICICodaLM
        sae: TopKSAE
        device: torch device

    Returns:
        features: numpy array of shape (N, d_hidden)
    """
    tensor_windows = torch.tensor(np.array(windows), dtype=torch.float32)
    dataset = TensorDataset(tensor_windows)
    model.eval()
    sae.eval()
    all_features = []
    with torch.no_grad():
        for (batch,) in DataLoader(dataset, batch_size=64, shuffle=False):
            _, h = model(batch.to(device), return_hidden=True)
            h = h[:, -1, :].cpu()
            _, z, _ = sae(h)
            all_features.append(z)
    return torch.cat(all_features, dim=0).numpy()
