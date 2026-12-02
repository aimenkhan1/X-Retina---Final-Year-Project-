"""Attention blocks used by the X-Retina hybrid (SE, CBAM, Transformer head).

All blocks work on a feature map of shape (batch, channels, height, width).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: learn one weight (0 to 1) per channel."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class ChannelAttention(nn.Module):
    """CBAM channel part: average-pool and max-pool go through one shared MLP."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )

    def forward(self, x):
        a = self.mlp(F.adaptive_avg_pool2d(x, 1))
        m = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(a + m)


class SpatialAttention(nn.Module):
    """CBAM spatial part: one weight (0 to 1) per pixel, from channel mean and channel max."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel attention, then spatial attention."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial(self.channel(x))


class TransformerHead(nn.Module):
    """Small Transformer encoder over the feature-map pixels (tokens).

    1x1 conv to d_model -> flatten to tokens -> add CLS token and position embedding
    -> encoder layers -> LayerNorm -> return the CLS vector (batch, d_model).
    If the feature map is not grid x grid, the position embedding is resized.
    """

    def __init__(self, in_channels: int, d_model: int = 256, depth: int = 2, heads: int = 8,
                 mlp_ratio: float = 2.0, dropout: float = 0.1, grid: int = 12):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by heads ({heads})")
        self.grid = int(grid)
        self.d_model = d_model
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, 1 + self.grid * self.grid, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=int(d_model * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def _position(self, h: int, w: int):
        if h == self.grid and w == self.grid:
            return self.pos
        cls_pos, grid_pos = self.pos[:, :1], self.pos[:, 1:]
        g = grid_pos.reshape(1, self.grid, self.grid, self.d_model).permute(0, 3, 1, 2)
        g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
        g = g.permute(0, 2, 3, 1).reshape(1, h * w, self.d_model)
        return torch.cat([cls_pos, g], dim=1)

    def forward(self, x):
        x = self.proj(x)
        b, _, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)                      # (b, h*w, d_model)
        tokens = torch.cat([self.cls.expand(b, -1, -1), tokens], dim=1)
        tokens = tokens + self._position(h, w)
        tokens = self.encoder(tokens)
        return self.norm(tokens[:, 0])
