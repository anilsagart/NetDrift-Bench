"""Transformer-class baselines matched to the benchmark's data modalities.

FTTransformerLite — feature-tokenizer transformer for tabular flow features
(Axes X and E). Each numeric feature becomes a learned token; a CLS token
aggregates through standard encoder blocks. Compact by design (paper baseline,
not SOTA chase): d=64, 3 layers, 4 heads.

PPITransformer — encoder over CESNET per-packet sequences (size, direction,
inter-packet time; 30 packets) concatenated with flow statistics (Axis T).

Payload-pretrained models (ET-BERT, YaTC) are OUT OF SCOPE by data reality:
they require raw packet bytes, which no flow-feature corpus ships. See paper §6.
"""
import numpy as np
import torch
import torch.nn as nn

DEVICE = ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")


class FTTransformerLite(nn.Module):
    def __init__(self, n_features, n_classes, d=64, layers=3, heads=4):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(n_features, d) * 0.02)
        self.biases = nn.Parameter(torch.zeros(n_features, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d * 2,
                                         dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x):                        # x: (B, F) standardized
        tok = x.unsqueeze(-1) * self.weights + self.biases     # (B, F, d)
        tok = torch.cat([self.cls.expand(x.size(0), -1, -1), tok], dim=1)
        return self.head(self.encoder(tok)[:, 0])


class PPITransformer(nn.Module):
    """Input: ppi (B, 30, 3) [ipt, dir, size] + flowstats (B, S)."""
    def __init__(self, n_stats, n_classes, d=64, layers=3, heads=4, seq_len=30):
        super().__init__()
        self.proj = nn.Linear(3, d)
        self.pos = nn.Parameter(torch.randn(1, seq_len + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=d * 2,
                                         dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.stats = nn.Sequential(nn.Linear(n_stats, d), nn.ReLU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, n_classes))

    def forward(self, ppi, stats):
        tok = torch.cat([self.cls.expand(ppi.size(0), -1, -1), self.proj(ppi)], dim=1)
        z = self.encoder(tok + self.pos[:, : tok.size(1)])[:, 0]
        return self.head(torch.cat([z, self.stats(stats)], dim=-1))


def train_tabular(Xtr, ytr, Xval, yval, n_classes, seed, epochs=15, bs=1024, lr=1e-3,
                  max_train=200_000, patience=3, verbose=False):
    """Train FTTransformerLite; returns fitted model + the (mu,sd)-standardizer closure."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if len(Xtr) > max_train:
        i = rng.choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[i], ytr[i]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    std = lambda x: ((x - mu) / sd).astype(np.float32)
    model = FTTransformerLite(Xtr.shape[1], n_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(std(Xtr)); ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xv = torch.tensor(std(Xval)).to(DEVICE); yv = torch.tensor(yval, dtype=torch.long).to(DEVICE)
    best, best_state, bad = -1.0, None, 0
    n = len(Xtr_t)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr_t[idx].to(DEVICE), ytr_t[idx].to(DEVICE)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = []
            for i in range(0, len(Xv), 4096):
                acc.append((model(Xv[i:i + 4096]).argmax(1) == yv[i:i + 4096]).float().mean().item())
            va = float(np.mean(acc))
        if verbose:
            print(f"    ep{ep} val_acc {va:.4f}")
        if va > best + 1e-4:
            best, best_state, bad = va, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, std


def predict_tabular(model, std, X, bs=4096):
    model.eval()
    out = []
    Xt = torch.tensor(std(X))
    with torch.no_grad():
        for i in range(0, len(Xt), bs):
            out.append(model(Xt[i:i + bs].to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)
