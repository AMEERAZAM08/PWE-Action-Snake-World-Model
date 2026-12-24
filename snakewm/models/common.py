"""Shared readout heads and tensor helpers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from snakewm.render import N_CELL_TYPES, PALETTE


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int | None = None, out: int | None = None):
        super().__init__()
        hidden = hidden or dim * 4
        out = out or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True, dropout=0.0)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        attn, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn
        x = x + self.mlp(self.n2(x))
        return x


class GridDecoder(nn.Module):
    def __init__(self, dim: int, n_cells: int, n_heads: int, from_slots: bool, n_slots: int = 16):
        super().__init__()
        self.from_slots = from_slots
        self.n_cells = n_cells
        if from_slots:
            # Persistent slots reconstruct the board with a flatten readout.
            self.proj = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(n_slots * dim, dim * 4),
                nn.GELU(),
                nn.Linear(dim * 4, n_cells * N_CELL_TYPES),
            )
        else:
            # Spatial tokens keep one feature per cell.
            self.norm = nn.LayerNorm(dim)
            self.cell = nn.Linear(dim, N_CELL_TYPES)
            self.pooled = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, n_cells * N_CELL_TYPES),
            )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        b = latent.size(0)
        if self.from_slots:
            return self.proj(latent).view(b, self.n_cells, N_CELL_TYPES)
        if latent.dim() == 3:
            return self.cell(self.norm(latent))
        return self.pooled(latent).view(b, self.n_cells, N_CELL_TYPES)


class EventHeads(nn.Module):
    def __init__(self, dim: int, n_cells: int, from_slots: bool):
        super().__init__()
        self.from_slots = from_slots
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(dim, 4 if dim % 4 == 0 else 1, batch_first=True, dropout=0.0)
        self.norm = nn.LayerNorm(dim)
        self.food = nn.Linear(dim, 1)
        self.collision = nn.Linear(dim, 1)
        self.stop = nn.Linear(dim, 1)
        self.value = nn.Linear(dim, 1)
        self.uncertainty = nn.Linear(dim, 1)
        self.spawn = nn.Linear(dim, n_cells)

    def pool(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() == 2:
            return latent
        if latent.dim() == 4:
            latent = latent.flatten(2).transpose(1, 2)
        query = self.query.expand(latent.size(0), -1, -1)
        pooled, _ = self.attn(query, self.norm(latent), self.norm(latent), need_weights=False)
        return pooled.squeeze(1)

    def forward(self, latent: torch.Tensor, action_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.pool(latent) + action_emb
        return {
            "food_logit": self.food(h).squeeze(-1),
            "collision_logit": self.collision(h).squeeze(-1),
            "stop_logit": self.stop(h).squeeze(-1),
            "value": self.value(h).squeeze(-1),
            "uncertainty": F.softplus(self.uncertainty(h).squeeze(-1)),
            "spawn_logits": self.spawn(h),
        }


def grid_logits_to_rgb(grid_logits: torch.Tensor, image_size: int, grid_size: int) -> torch.Tensor:
    probs = grid_logits.softmax(dim=-1)
    palette = torch.tensor(PALETTE, device=grid_logits.device, dtype=grid_logits.dtype) / 255.0
    cells = probs @ palette  # [B, C, 3]
    b = cells.size(0)
    cells = cells.view(b, grid_size, grid_size, 3).permute(0, 3, 1, 2)
    cell = image_size // grid_size
    return cells.repeat_interleave(cell, dim=2).repeat_interleave(cell, dim=3)


def clone_module(module: nn.Module) -> nn.Module:
    ema = copy.deepcopy(module)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()
    return ema


@torch.no_grad()
def ema_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
