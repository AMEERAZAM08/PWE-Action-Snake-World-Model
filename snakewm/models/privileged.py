"""Privileged full-state diagnostic. Sees the grid, never RGB."""

from __future__ import annotations

import torch
import torch.nn as nn

from snakewm.env import N_ACTIONS
from snakewm.models.common import EventHeads, GridDecoder, TransformerBlock, count_parameters
from snakewm.render import N_CELL_TYPES


class PrivilegedWorldModel(nn.Module):
    name = "privileged"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg.embed_dim
        self.cell = nn.Embedding(N_CELL_TYPES, dim)
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_patches, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.action_emb = nn.Embedding(N_ACTIONS, dim)
        self.encoder = nn.ModuleList([TransformerBlock(dim, cfg.n_heads) for _ in range(2)])
        self.dyn = nn.ModuleList([TransformerBlock(dim, cfg.n_heads) for _ in range(2)])
        self.norm = nn.LayerNorm(dim)
        self.decoder = GridDecoder(dim, cfg.n_patches, cfg.n_heads, from_slots=False)
        self.heads = EventHeads(dim, cfg.n_patches, from_slots=False)

    def encode(self, frames, past_actions, grids=None):
        if grids is None:
            raise ValueError("Privileged model requires grids")
        tokens = self.cell(grids[:, -1].reshape(grids.size(0), -1)) + self.pos
        for block in self.encoder:
            tokens = block(tokens)
        return self.norm(tokens)

    def target_encode(self, frames, past_actions, grids=None):
        return self.encode(frames, past_actions, grids=grids)

    def imagine_step(self, latent, action, grids=None):
        a = self.action_emb(action)
        nxt = latent + a.unsqueeze(1)
        for block in self.dyn:
            nxt = block(nxt)
        nxt = self.norm(nxt)
        out = self.heads(nxt, a)
        out["latent"] = nxt
        out["grid_logits"] = self.decoder(nxt)
        return out

    def decode_grid(self, latent, grids=None):
        return self.decoder(latent)

    def update_ema(self, decay: float) -> None:
        return None

    def n_params(self) -> int:
        return count_parameters(self)
