"""PWE-Action: persistent world slots bound onto spatial tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from snakewm.env import N_ACTIONS
from snakewm.models.common import (
    EventHeads,
    GridDecoder,
    clone_module,
    count_parameters,
    ema_update,
)


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int, n_patches: int, context: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, dim))
        self.time = nn.Parameter(torch.zeros(1, context, 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.time, std=0.02)
        self.context = context

    def forward(self, frames: torch.Tensor, t_idx: int | None = None) -> torch.Tensor:
        # [B, 3, H, W] -> [B, N, D]
        x = self.proj(frames).flatten(2).transpose(1, 2)
        if x.size(1) == self.pos.size(1):
            x = x + self.pos
        if t_idx is not None:
            x = x + self.time[:, t_idx]
        return x


class PerceiverLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.norm_s = nn.LayerNorm(dim)
        self.norm_x = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True, dropout=0.0)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, slots: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attn(
            self.norm_s(slots),
            self.norm_x(patches),
            self.norm_x(patches),
            need_weights=False,
        )
        slots = slots + attended
        slots = slots + self.mlp(self.norm_m(slots))
        return slots


class SlotMemory(nn.Module):
    def __init__(self, dim: int, n_slots: int, n_heads: int, competition: bool, n_layers: int = 2):
        super().__init__()
        self.n_slots = n_slots
        self.competition = competition
        self.slots = nn.Parameter(torch.randn(1, n_slots, dim) * 0.02)
        self.layers = nn.ModuleList([PerceiverLayer(dim, n_heads) for _ in range(n_layers)])
        self.readout = nn.ModuleList([PerceiverLayer(dim, n_heads) for _ in range(2)])
        self.bind = nn.ModuleList([PerceiverLayer(dim, n_heads) for _ in range(2)])
        self.gate = nn.Linear(dim * 2, dim)
        if competition:
            self.comp_q = nn.Linear(dim, dim)
            self.comp_k = nn.Linear(dim, dim)

    def init(self, batch: int) -> torch.Tensor:
        return self.slots.expand(batch, -1, -1).contiguous()

    def update(self, memory: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        proposal = memory
        for layer in self.layers:
            proposal = layer(proposal, patches)
        if self.competition:
            logits = torch.matmul(self.comp_q(patches), self.comp_k(proposal).transpose(1, 2))
            logits = logits / proposal.size(-1) ** 0.5
            assign = logits.softmax(dim=-1)
            denom = assign.sum(dim=1).clamp_min(1e-6).unsqueeze(-1)
            competed = torch.matmul(assign.transpose(1, 2), patches) / denom
            proposal = proposal + competed
        gate = torch.sigmoid(self.gate(torch.cat([memory, proposal], dim=-1)))
        return (1.0 - gate) * memory + gate * proposal

    def read(self, memory: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        for layer in self.readout:
            memory = layer(memory, patches)
        return memory

    def bind_tokens(self, patches: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        tokens = patches
        for layer in self.bind:
            tokens = layer(tokens, memory)
        return tokens


class SpatialDynamics(nn.Module):
    """Local residual updates keep head motion aligned with the 10x10 board."""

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
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, action_emb: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        side = int(n ** 0.5)
        grid = tokens.transpose(1, 2).view(b, d, side, side)
        grid = grid + self.act(action_emb)[:, :, None, None]
        grid = grid + self.block(grid)
        tokens = grid.flatten(2).transpose(1, 2)
        return self.norm(tokens)


class PWEEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg.embed_dim
        self.patch = PatchEmbed(dim, cfg.patch_size, cfg.n_patches, context=cfg.context)
        self.memory = SlotMemory(dim, cfg.n_slots, cfg.n_heads, cfg.slot_competition)
        self.action_emb = nn.Embedding(N_ACTIONS, dim)

    def forward_with_memory(
        self, frames: torch.Tensor, past_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = frames.shape[:2]
        memory = self.memory.init(b)
        patches = None
        for i in range(t):
            patches = self.patch(frames[:, i], t_idx=i)
            if i > 0:
                patches = patches + self.action_emb(past_actions[:, i]).unsqueeze(1)
            memory = self.memory.update(memory, patches)
        memory = self.memory.read(memory, patches)
        tokens = self.memory.bind_tokens(patches, memory)
        return tokens, memory, patches

    def forward(self, frames: torch.Tensor, past_actions: torch.Tensor) -> torch.Tensor:
        tokens, _, _ = self.forward_with_memory(frames, past_actions)
        return tokens


class PWEActionWorldModel(nn.Module):
    name = "pwe"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dim = cfg.embed_dim
        self.encoder = PWEEncoder(cfg)
        self.ema_encoder = clone_module(self.encoder)
        self.action_emb = nn.Embedding(N_ACTIONS, dim)
        self.dynamics = SpatialDynamics(dim)
        self.decoder = GridDecoder(dim, cfg.n_patches, cfg.n_heads, from_slots=False)
        self.heads = EventHeads(dim, cfg.n_patches, from_slots=False)

    def encode(self, frames, past_actions, grids=None):
        return self.encoder(frames, past_actions)

    @torch.no_grad()
    def target_encode(self, frames, past_actions, grids=None):
        return self.ema_encoder(frames, past_actions)

    def imagine_step(self, latent, action, grids=None):
        a = self.action_emb(action)
        nxt = self.dynamics(latent, a)
        out = self.heads(nxt, a)
        out["latent"] = nxt
        out["grid_logits"] = self.decoder(nxt)
        return out

    def decode_grid(self, latent, grids=None):
        return self.decoder(latent)

    def update_ema(self, decay: float) -> None:
        ema_update(self.ema_encoder, self.encoder, decay)

    def n_params(self) -> int:
        return count_parameters(self)

    def slot_diversity(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() != 3:
            return latent.new_zeros(())
        normed = F.normalize(latent, dim=-1)
        sim = torch.matmul(normed, normed.transpose(1, 2))
        n = sim.size(-1)
        eye = torch.eye(n, device=sim.device).unsqueeze(0)
        off = sim * (1.0 - eye)
        return off.pow(2).mean()
