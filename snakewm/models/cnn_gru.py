"""Spatial CNN + GRU world model baseline."""

from __future__ import annotations

import torch
import torch.nn as nn

from snakewm.env import N_ACTIONS
from snakewm.models.common import (
    EventHeads,
    GridDecoder,
    clone_module,
    count_parameters,
    ema_update,
)


class FrameCNN(nn.Module):
    """Keep a 10x10 spatial map so head, body, and food positions survive encoding."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(96, dim, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        squeeze_t = False
        if frames.dim() == 4:
            frames = frames.unsqueeze(1)
            squeeze_t = True
        b, t, c, h, w = frames.shape
        feat = self.net(frames.reshape(b * t, c, h, w))
        feat = feat.flatten(2).transpose(1, 2).view(b, t, -1, feat.size(1))
        return feat[:, 0] if squeeze_t else feat


class ConvGRUCell(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gates = nn.Conv2d(dim * 2, dim * 2, 3, padding=1)
        self.cand = nn.Conv2d(dim * 2, dim, 3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat([x, h], dim=1)
        reset, update = self.gates(stacked).chunk(2, dim=1)
        reset = torch.sigmoid(reset)
        update = torch.sigmoid(update)
        cand = torch.tanh(self.cand(torch.cat([x, reset * h], dim=1)))
        return (1.0 - update) * h + update * cand


class SpatialDynamics(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.act = nn.Linear(dim, dim)
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )

    def forward(self, tokens: torch.Tensor, action_emb: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        side = int(n ** 0.5)
        grid = tokens.transpose(1, 2).view(b, d, side, side)
        grid = grid + self.act(action_emb)[:, :, None, None]
        grid = grid + self.block(grid)
        return grid.flatten(2).transpose(1, 2)


class CNNGRUWorldModel(nn.Module):
    name = "cnn_gru"

    def __init__(self, cfg, action_conditioned: bool = True):
        super().__init__()
        self.cfg = cfg
        self.action_conditioned = action_conditioned
        dim = cfg.embed_dim
        self.cnn = FrameCNN(dim)
        self.action_emb = nn.Embedding(N_ACTIONS, dim)
        self.temporal = ConvGRUCell(dim)
        self.dyn = SpatialDynamics(dim)
        self.decoder = GridDecoder(dim, cfg.n_patches, cfg.n_heads, from_slots=False)
        self.heads = EventHeads(dim, cfg.n_patches, from_slots=False)
        self.ema_cnn = clone_module(self.cnn)
        self.ema_temporal = clone_module(self.temporal)

    def _encode_maps(self, cnn: FrameCNN, temporal: ConvGRUCell, frames, past_actions):
        feat = cnn(frames)
        b, t, n, d = feat.shape
        side = int(n ** 0.5)
        h = feat.new_zeros(b, d, side, side)
        for i in range(t):
            x = feat[:, i].transpose(1, 2).view(b, d, side, side)
            if i > 0:
                act = self.action_emb(past_actions[:, i])[:, :, None, None]
                x = x + act
            h = temporal(x, h)
        return h.flatten(2).transpose(1, 2)

    def encode(self, frames, past_actions, grids=None):
        return self._encode_maps(self.cnn, self.temporal, frames, past_actions)

    @torch.no_grad()
    def target_encode(self, frames, past_actions, grids=None):
        return self._encode_maps(self.ema_cnn, self.ema_temporal, frames, past_actions)

    def imagine_step(self, latent, action, grids=None):
        a = self.action_emb(action)
        if not self.action_conditioned:
            a = torch.zeros_like(a)
        nxt = self.dyn(latent, a)
        out = self.heads(nxt, a if self.action_conditioned else torch.zeros_like(a))
        out["latent"] = nxt
        out["grid_logits"] = self.decoder(nxt)
        return out

    def decode_grid(self, latent, grids=None):
        return self.decoder(latent)

    def ema_modules(self):
        return [self.ema_cnn, self.ema_temporal]

    def update_ema(self, decay: float) -> None:
        ema_update(self.ema_cnn, self.cnn, decay)
        ema_update(self.ema_temporal, self.temporal, decay)

    def n_params(self) -> int:
        return count_parameters(self)
