"""Sanity baselines: copy the last observation and ignore the action."""

from __future__ import annotations

import torch
import torch.nn as nn

from snakewm.models.common import count_parameters
from snakewm.render import N_CELL_TYPES, PALETTE


def decode_frames_to_logits(frames: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Nearest-palette decode of the last RGB frame into cell logits."""
    b, _, h, w = frames.shape
    cell = h // grid_size
    patches = frames.unfold(2, cell, cell).unfold(3, cell, cell)
    # [B, 3, G, G, cell, cell]
    mean = patches.mean(dim=(-1, -2)).permute(0, 2, 3, 1).reshape(b, grid_size * grid_size, 3)
    palette = torch.tensor(PALETTE, device=frames.device, dtype=frames.dtype) / 255.0
    dist = ((mean.unsqueeze(2) - palette.view(1, 1, N_CELL_TYPES, 3)) ** 2).sum(dim=-1)
    labels = dist.argmin(dim=-1)
    logits = torch.zeros(b, grid_size * grid_size, N_CELL_TYPES, device=frames.device)
    logits.scatter_(2, labels.unsqueeze(-1), 8.0)
    return logits


class CopyLastWorldModel(nn.Module):
    name = "copy_last"

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def encode(self, frames, past_actions, grids=None):
        return frames[:, -1]

    def imagine_step(self, latent, action, grids=None):
        b = latent.size(0)
        device = latent.device
        n_cells = self.cfg.n_patches
        zeros = torch.zeros(b, device=device)
        grid_logits = decode_frames_to_logits(latent, self.cfg.grid_size)
        return {
            "latent": latent,
            "grid_logits": grid_logits,
            "food_logit": zeros - 4.0,
            "collision_logit": zeros - 4.0,
            "stop_logit": zeros - 4.0,
            "value": zeros,
            "uncertainty": zeros,
            "spawn_logits": torch.zeros(b, n_cells, device=device),
        }

    def decode_grid(self, latent, grids=None):
        return self.imagine_step(latent, None, grids=grids)["grid_logits"]

    def n_params(self) -> int:
        return count_parameters(self)


class ActionBlindWorldModel(nn.Module):
    """Same CNN encoder as the GRU baseline, but actions never enter dynamics."""

    name = "action_blind"

    def __init__(self, cfg):
        super().__init__()
        from snakewm.models.cnn_gru import CNNGRUWorldModel

        self.inner = CNNGRUWorldModel(cfg, action_conditioned=False)

    def encode(self, frames, past_actions, grids=None):
        return self.inner.encode(frames, past_actions, grids=grids)

    def imagine_step(self, latent, action, grids=None):
        blind = torch.zeros_like(action)
        return self.inner.imagine_step(latent, blind, grids=grids)

    def decode_grid(self, latent, grids=None):
        return self.inner.decode_grid(latent, grids=grids)

    def n_params(self) -> int:
        return self.inner.n_params()

    def ema_modules(self):
        return self.inner.ema_modules()

    def update_ema(self, decay: float) -> None:
        self.inner.update_ema(decay)

    def target_encode(self, frames, past_actions, grids=None):
        return self.inner.target_encode(frames, past_actions, grids=grids)
