"""Test-time augmentation: predict each image in 4 flipped versions. Owner: Aiman.

The model was trained with horizontal and vertical flips, so these versions are realistic inputs.
(We do not use 90-degree turns: the model never saw them.)
"""
import numpy as np
import torch

# dims to flip for each variant: as it is, left-right, up-down, both (= turned by 180 degrees)
FLIPS = ((), (3,), (2,), (2, 3))


@torch.no_grad()
def predict_flip_variants(model, loader, device="cuda", amp=True, flips=FLIPS):
    """Returns (true grades [N], probabilities [n_variants, N, 5]). Variant 0 is the plain, unflipped image,
    so probabilities[0] equals what Trainer.predict gives. The TTA answer is probabilities.mean(0)."""
    model.eval()
    on_cuda = str(device).startswith("cuda")
    ys, probs = [], [[] for _ in flips]
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        for j, dims in enumerate(flips):
            xv = torch.flip(x, dims=dims) if dims else x
            with torch.autocast(device_type="cuda" if on_cuda else "cpu", enabled=bool(amp) and on_cuda):
                logits = model(xv)
            probs[j].append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.stack([np.concatenate(p) for p in probs])
