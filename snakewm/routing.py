"""Token routing comparisons at a matched patch budget."""

from __future__ import annotations

import json

import numpy as np
import torch

from snakewm.config import Config, resolve_path
from snakewm.dataset import WindowSampler, batch_to_torch, load_splits
from snakewm.device import resolve_device
from snakewm.metrics import board_metrics, decode_grids, mean_dict
from snakewm.models.pwe_action import PWEActionWorldModel
from snakewm.train import load_checkpoint


def _select(scores: torch.Tensor, budget: int) -> torch.Tensor:
    return torch.topk(scores, k=budget, dim=-1).indices


@torch.no_grad()
def patch_scores(kind: str, frames: torch.Tensor, patches: torch.Tensor, budget: int, rng: np.random.Generator):
    # frames: [B, T, 3, H, W]; patches: [B, N, D]
    b, n, _ = patches.shape
    if kind == "random":
        scores = torch.from_numpy(rng.random((b, n)).astype(np.float32)).to(patches.device)
    elif kind == "motion":
        delta = (frames[:, -1] - frames[:, -2]).abs().mean(dim=1)
        cell = frames.shape[-1] // int(n ** 0.5)
        scores = torch.nn.functional.avg_pool2d(delta.unsqueeze(1), cell).flatten(1)
    elif kind == "similarity":
        mean = patches.mean(dim=1, keepdim=True)
        scores = 1.0 - torch.nn.functional.cosine_similarity(patches, mean, dim=-1)
    elif kind == "future":
        # Marginal proxy: patches whose features differ most from the previous encoded frame.
        scores = patches.pow(2).mean(dim=-1)
    else:
        raise ValueError(kind)
    return _select(scores, budget)


def evaluate_routing(cfg: Config, budget: int = 32, split: str = "test") -> dict:
    device = resolve_device(cfg.device)
    stores = load_splits(cfg)
    model = load_checkpoint(cfg, "pwe", device)
    if not isinstance(model, PWEActionWorldModel):
        raise TypeError("routing evaluation expects a trained PWE model")
    sampler = WindowSampler(stores[split], cfg.context, 1, seed=4)
    methods = ("random", "motion", "similarity", "future")
    report = {"budget": budget, "full_tokens": cfg.n_patches, "methods": {}}
    rng = np.random.default_rng(0)
    n_batches = max(1, min(10, len(sampler.index) // cfg.batch_size))

    for kind in methods:
        rows = []
        for _ in range(n_batches):
            batch = batch_to_torch(sampler.sample(cfg.batch_size), device)
            frames = batch["frames"]
            tokens, memory, patches = model.encoder.forward_with_memory(frames, batch["past_actions"])
            idx = patch_scores(kind, frames, patches, budget, rng)
            gathered = torch.gather(patches, 1, idx.unsqueeze(-1).expand(-1, -1, patches.size(-1)))
            memory = model.encoder.memory.update(memory, gathered)
            tokens = model.encoder.memory.bind_tokens(patches, memory)
            pred = model.imagine_step(tokens, batch["actions"][:, 0])
            pred_grids = decode_grids(pred["grid_logits"], cfg.grid_size)
            true_grids = batch["future_grids"][:, 0].cpu().numpy()
            pred_logits = pred["grid_logits"].detach().cpu().numpy()
            for pg, tg, lg in zip(pred_grids, true_grids, pred_logits):
                rows.append(board_metrics(pg, tg, logits=lg))
        report["methods"][kind] = mean_dict(rows)

    out = resolve_path(cfg.output_dir) / cfg.name / "pwe" / "routing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report
