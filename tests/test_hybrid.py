"""Tests for the attention blocks and the hybrid. A small backbone (EfficientNet-B0, no download) keeps them fast."""
import itertools

import pytest
import torch
import torch.nn as nn

from src.models.attention import CBAM, SEBlock, TransformerHead
from src.models.hybrid import XRetinaHybrid, count_params, switch_tag

BACKBONE = "efficientnet_b0"
COMBOS = list(itertools.product([False, True], repeat=3))


def make(se, cbam, tr, **kw):
    torch.manual_seed(0)
    return XRetinaHybrid(backbone=BACKBONE, pretrained=False, use_se=se, use_cbam=cbam,
                         use_transformer=tr, d_model=64, depth=1, heads=4, grid=3, **kw)


@pytest.mark.parametrize("se,cbam,tr", COMBOS)
def test_output_shape_every_switch(se, cbam, tr):
    m = make(se, cbam, tr).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 96, 96))
    assert out.shape == (2, 5)
    assert torch.isfinite(out).all()


def test_gradients_flow_everywhere():
    m = make(True, True, True).train()
    x, y = torch.randn(4, 3, 96, 96), torch.tensor([0, 1, 2, 3])
    nn.CrossEntropyLoss()(m(x), y).backward()
    for name, p in m.named_parameters():
        if not name.startswith("backbone."):
            assert p.grad is not None, f"no gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"bad gradient for {name}"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.backbone.parameters())


def test_each_switch_changes_parameter_count():
    base = count_params(make(False, False, False))
    for i in range(3):
        flags = [False, False, False]
        flags[i] = True
        assert count_params(make(*flags)) > base, f"switch {i} did not add parameters"
    assert count_params(make(True, True, True)) > max(count_params(make(*f)) for f in
                                                       [(1, 0, 0), (0, 1, 0), (0, 0, 1)])


def test_all_off_is_backbone_plus_linear():
    m = make(False, False, False)
    expected = count_params(m.backbone) + m.backbone.num_features * 5 + 5
    assert count_params(m) == expected


def test_attention_only_shrinks_features_and_keeps_shape():
    x = torch.randn(2, 32, 6, 6)
    for blk in (SEBlock(32, 4), CBAM(32, 4)):
        y = blk(x)
        assert y.shape == x.shape
        assert (y.abs() <= x.abs() + 1e-6).all()       # weights are between 0 and 1


def test_transformer_head_other_grid_size():
    head = TransformerHead(32, d_model=32, depth=1, heads=4, grid=4).eval()
    with torch.no_grad():
        a = head(torch.randn(2, 32, 4, 4))             # exact grid
        b = head(torch.randn(2, 32, 6, 5))             # resized position embedding
    assert a.shape == (2, 32) and b.shape == (2, 32)


def test_bad_heads_raises():
    with pytest.raises(ValueError):
        TransformerHead(32, d_model=30, heads=4)


def test_eval_is_deterministic():
    m = make(True, True, True).eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(m(x), m(x))


def test_tag_and_classifier_access():
    assert switch_tag(True, True, True) == "se_cbam_tr"
    assert switch_tag(False, False, False) == "plain"
    assert make(True, False, False).get_classifier().out_features == 5
