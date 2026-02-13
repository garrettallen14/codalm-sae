"""
CodaLM models for whale coda sequence prediction.

SimpleCodaLM: GPT-2-style transformer for discrete token sequences (v1/v3).
ICICodaLM: GPT-2-style transformer for continuous ICI vector sequences (v2).

Both: 4 layers, 4 heads, d_model=128. ~824K params.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# SimpleCodaLM (v1 researcher tokens, v3 learned K-means tokens)
# ---------------------------------------------------------------------------

class SimpleCodaLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 context_length=32, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.context_length = context_length

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer('causal_mask', mask)

    def forward(self, x, return_hidden=False):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(pos)
        h = self.transformer(h, mask=self.causal_mask[:T, :T])
        h = self.ln_f(h)
        logits = self.head(h)
        if return_hidden:
            return logits, h
        return logits

    def get_activations(self, x, layer_idx=None):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(pos)

        if layer_idx is not None:
            for i, layer in enumerate(self.transformer.layers):
                h = layer(h, src_mask=self.causal_mask[:T, :T])
                if i == layer_idx:
                    return h

        h = self.transformer(h, mask=self.causal_mask[:T, :T])
        return h

    def forward_with_steering(self, x, steering_vector=None, steering_layer=1, alpha=1.0):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.token_emb(x) + self.pos_emb(pos)

        for i, layer in enumerate(self.transformer.layers):
            h = layer(h, src_mask=self.causal_mask[:T, :T])
            if steering_vector is not None and i == steering_layer:
                h = h + alpha * steering_vector.unsqueeze(0).unsqueeze(0)

        h = self.ln_f(h)
        return self.head(h)


def load_checkpoint(checkpoint_path, device="cpu"):
    """Load a trained SimpleCodaLM from checkpoint."""
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = SimpleCodaLM(
        vocab_size=ckpt['vocab_size'],
        d_model=128, n_heads=4, n_layers=4, context_length=32,
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    model.to(device)
    return model, ckpt


def train_codalm(windows, vocab_size, device, n_epochs=30, context_length=32):
    """Train SimpleCodaLM on token windows (v1/v3).

    Args:
        windows: list of token lists (each length context_length+1, input+target)
        vocab_size: vocabulary size
        device: torch device
        n_epochs: training epochs

    Returns:
        model: trained model in eval mode
        best_loss: best training loss achieved
    """
    tensor_data = torch.tensor(windows, dtype=torch.long)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True,
                        drop_last=len(windows) > 64)

    model = SimpleCodaLM(vocab_size, d_model=128, context_length=context_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_loss = float('inf')
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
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
            n_batches += 1
        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss

    model.eval()
    return model, best_loss


def extract_activations(model, windows, layer_idx=1, batch_size=128, device=None):
    """Extract mean-pooled activations from SimpleCodaLM."""
    if device is None:
        device = next(model.parameters()).device
    all_acts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.tensor(windows[start:start + batch_size], dtype=torch.long).to(device)
            h = model.get_activations(batch, layer_idx=layer_idx)
            all_acts.append(h.mean(dim=1).cpu())
    return torch.cat(all_acts, dim=0)


def extract_last_hidden(model, windows, device=None, batch_size=64):
    """Extract last-position hidden states from SimpleCodaLM."""
    if device is None:
        device = next(model.parameters()).device
    tensor_windows = torch.tensor(windows, dtype=torch.long)
    dataset = TensorDataset(tensor_windows)
    model.eval()
    all_hidden = []
    with torch.no_grad():
        for (batch,) in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            _, h = model(batch.to(device), return_hidden=True)
            all_hidden.append(h[:, -1, :].cpu())
    return torch.cat(all_hidden, dim=0)


# ---------------------------------------------------------------------------
# ICICodaLM (v2 continuous ICI vectors)
# ---------------------------------------------------------------------------

class ICICodaLM(nn.Module):
    def __init__(self, d_input=9, d_model=128, n_heads=4, n_layers=4,
                 context_length=32, dropout=0.1):
        super().__init__()
        self.d_input = d_input
        self.d_model = d_model
        self.context_length = context_length

        self.input_proj = nn.Linear(d_input, d_model)
        self.pos_emb = nn.Embedding(context_length, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, d_input)

        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer('causal_mask', mask)

    def forward(self, x, return_hidden=False):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.transformer(h, mask=self.causal_mask[:T, :T])
        h = self.ln_f(h)
        preds = self.output_head(h)
        if return_hidden:
            return preds, h
        return preds

    def get_activations(self, x, layer_idx=None):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)

        if layer_idx is not None:
            for i, layer in enumerate(self.transformer.layers):
                h = layer(h, src_mask=self.causal_mask[:T, :T])
                if i == layer_idx:
                    return h

        h = self.transformer(h, mask=self.causal_mask[:T, :T])
        return h

    def forward_with_steering(self, x, steering_vector=None, steering_layer=1, alpha=1.0):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)

        for i, layer in enumerate(self.transformer.layers):
            h = layer(h, src_mask=self.causal_mask[:T, :T])
            if steering_vector is not None and i == steering_layer:
                h = h + alpha * steering_vector.unsqueeze(0).unsqueeze(0)

        h = self.ln_f(h)
        return self.output_head(h)

    def forward_with_steering_hidden(self, x, steering_vector=None, steering_layer=1, alpha=1.0):
        """Forward with steering, also returns hidden states for SAE analysis."""
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)

        for i, layer in enumerate(self.transformer.layers):
            h = layer(h, src_mask=self.causal_mask[:T, :T])
            if steering_vector is not None and i == steering_layer:
                h = h + alpha * steering_vector.unsqueeze(0).unsqueeze(0)

        h = self.ln_f(h)
        preds = self.output_head(h)
        return preds, h


def load_ici_checkpoint(checkpoint_path, device="cpu"):
    """Load a trained ICICodaLM from checkpoint."""
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model = ICICodaLM(
        d_input=ckpt.get('d_input', 9),
        d_model=128, n_heads=4, n_layers=4, context_length=32,
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    model.to(device)
    return model, ckpt


def train_ici_codalm(windows, device, n_epochs=30, context_length=32, d_input=9):
    """Train ICICodaLM on ICI vector windows with MSE loss (v2).

    Args:
        windows: list of np.ndarray, each (context_length+1, d_input)
        device: torch device
        n_epochs: training epochs

    Returns:
        model: trained model in eval mode
        best_loss: best training loss achieved
    """
    tensor_data = torch.tensor(np.array(windows), dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=64, shuffle=True,
                        drop_last=len(windows) > 64)

    model = ICICodaLM(d_input=d_input, d_model=128, context_length=context_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    best_loss = float('inf')
    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        n_batches = 0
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
            n_batches += 1
        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss

    model.eval()
    return model, best_loss


def extract_activations_ici(model, windows, layer_idx=1, batch_size=128, device=None):
    """Extract mean-pooled activations from ICICodaLM."""
    if device is None:
        device = next(model.parameters()).device
    all_acts = []
    model.eval()
    tensor_data = torch.tensor(np.array(windows), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(tensor_data), batch_size):
            batch = tensor_data[start:start + batch_size].to(device)
            h = model.get_activations(batch, layer_idx=layer_idx)
            all_acts.append(h.mean(dim=1).cpu())
    return torch.cat(all_acts, dim=0)


def extract_last_hidden_ici(model, windows, device=None, batch_size=64):
    """Extract last-position hidden states from ICICodaLM."""
    if device is None:
        device = next(model.parameters()).device
    tensor_windows = torch.tensor(np.array(windows), dtype=torch.float32)
    dataset = TensorDataset(tensor_windows)
    model.eval()
    all_hidden = []
    with torch.no_grad():
        for (batch,) in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            _, h = model(batch.to(device), return_hidden=True)
            all_hidden.append(h[:, -1, :].cpu())
    return torch.cat(all_hidden, dim=0)
