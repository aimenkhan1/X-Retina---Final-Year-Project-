"""Embeddings of a network, and a linear head trained on them. Owner: Aiman (Step 4).

The network is frozen: its pooled features (the embedding) are computed once, and only a small linear layer
(the head, embedding -> 5 grade scores) is trained. This is quick, so seeds and variants are cheap.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.stats import confusion, metrics_from_cm


@torch.no_grad()
def extract_embeddings(model, loader, device="cuda", amp=True):
    """Returns (embeddings [N, D], true grades [N]). The embedding is what the classifier layer receives."""
    model.eval()
    on_cuda = str(device).startswith("cuda")
    embs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda" if on_cuda else "cpu", enabled=bool(amp) and on_cuda):
            feat = model.forward_head(model.forward_features(x), pre_logits=True)
        embs.append(feat.float().cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(embs), np.concatenate(ys)


@torch.no_grad()
def head_probs(head, X, device="cuda", chunk=8192):
    """Grade probabilities [N, 5] of a head for the embeddings X."""
    head.eval()
    out = []
    for i in range(0, len(X), chunk):
        xb = torch.as_tensor(np.asarray(X[i:i + chunk]), dtype=torch.float32, device=device)
        out.append(torch.softmax(head(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def train_linear_head(X_train, y_train, val_sets, n_classes=5, class_weights=None, seed=42, lr=1e-3,
                      weight_decay=1e-4, epochs=60, patience=8, batch_size=512, device="cuda"):
    """Train a linear head with AdamW and cross-entropy. val_sets = {name: (X_val, y_val)} of REAL validation data.
    Early stopping on the mean QWK over the validation sets. Returns (best head state, best val QWK, best epoch, history)."""
    torch.manual_seed(seed)
    head = nn.Linear(X_train.shape[1], n_classes).to(device)
    Xt = torch.as_tensor(np.asarray(X_train), dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(y_train), dtype=torch.long, device=device)
    w = None if class_weights is None else torch.as_tensor(np.asarray(class_weights), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best_q, best_epoch, best_state, bad, hist = -1e9, 0, copy.deepcopy(head.state_dict()), 0, []
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(yt), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(yt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(head(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        q = float(np.mean([metrics_from_cm(confusion(yv, head_probs(head, Xv, device).argmax(1), n_classes))[0]
                           for Xv, yv in val_sets.values()]))
        hist.append(dict(epoch=epoch, train_loss=total / len(yt), val_qwk=q))
        if q > best_q + 1e-6:
            best_q, best_epoch, best_state, bad = q, epoch, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, best_q, best_epoch, hist
