"""Tests for src/heads.py (needs torch)."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.stats import confusion, metrics_from_cm
from src.heads import extract_embeddings, head_probs, train_linear_head


class _Tiny(nn.Module):
    """Has the same two methods as a timm network: forward_features and forward_head(pre_logits=True)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 6, 3, padding=1)
        self.classifier = nn.Linear(6, 5)

    def forward_features(self, x):
        return torch.relu(self.conv(x))

    def forward_head(self, f, pre_logits=False):
        f = f.mean((2, 3))
        return f if pre_logits else self.classifier(f)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def _clusters(n_per=(300, 60, 60, 30, 30), dim=10, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    X = np.concatenate([rng.normal(0, noise, (n, dim)) + 3.0 * np.eye(5, dim)[c] for c, n in enumerate(n_per)]).astype(np.float32)
    y = np.repeat(np.arange(5), n_per)
    return X, y


def test_embeddings_are_what_the_classifier_receives():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(10, 3, 8, 8, generator=g)
    y = torch.randint(0, 5, (10,), generator=g)
    model = _Tiny().eval()
    emb, ys = extract_embeddings(model, DataLoader(TensorDataset(x, y), batch_size=4), device="cpu", amp=False)
    assert emb.shape == (10, 6) and (ys == y.numpy()).all()
    with torch.no_grad():
        assert np.allclose(model.classifier(torch.as_tensor(emb)).numpy(), model(x).numpy(), atol=1e-5)


def test_head_probabilities_sum_to_one():
    head = nn.Linear(10, 5)
    p = head_probs(head, np.random.default_rng(0).normal(size=(50, 10)).astype(np.float32), device="cpu", chunk=16)
    assert p.shape == (50, 5) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_head_learns_separable_data_and_stops_early():
    X, y = _clusters(noise=0.5)
    Xv, yv = _clusters(noise=0.5, seed=1)
    state, best_q, best_epoch, hist = train_linear_head(
    X, y, {"v": (Xv, yv)},
    epochs=100,
    patience=15,
    batch_size=32,
    lr=0.01,
    device="cpu"
)

    head = nn.Linear(10, 5); head.load_state_dict(state)
    q = metrics_from_cm(confusion(yv, head_probs(head, Xv, "cpu").argmax(1)))[0]
    assert q > 0.9 and abs(q - best_q) < 1e-9
    assert 1 <= best_epoch <= len(hist) <= 40


def test_class_weights_raise_the_recall_of_the_rare_class():
    X, y = _clusters(n_per=(600, 20, 20, 20, 20), noise=2.0)
    Xv, yv = _clusters(n_per=(300, 60, 60, 60, 60), noise=2.0, seed=3)
    def rare_recall(w):
        state, *_ = train_linear_head(X, y, {"v": (Xv, yv)}, class_weights=w, epochs=30, patience=30, device="cpu", seed=5)
        head = nn.Linear(10, 5); head.load_state_dict(state)
        cm = confusion(yv, head_probs(head, Xv, "cpu").argmax(1))
        return np.mean([cm[c, c] / cm[c].sum() for c in range(1, 5)])
    assert rare_recall(np.array([0.2, 3, 3, 3, 3], dtype=np.float32)) >= rare_recall(None)


def test_same_seed_gives_the_same_head():
    X, y = _clusters(); Xv, yv = _clusters(seed=1)
    a = train_linear_head(X, y, {"v": (Xv, yv)}, epochs=5, patience=5, device="cpu", seed=9)[0]["weight"]
    b = train_linear_head(X, y, {"v": (Xv, yv)}, epochs=5, patience=5, device="cpu", seed=9)[0]["weight"]
    assert torch.equal(a, b)
