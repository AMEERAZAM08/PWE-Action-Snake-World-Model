"""Dynamics and event evaluation, including open-loop rollouts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from snakewm.config import Config, resolve_path
from snakewm.dataset import WindowSampler, batch_to_torch, load_splits
from snakewm.device import resolve_device
from snakewm.metrics import binary_scores, board_metrics, decode_grids, mean_dict
from snakewm.models.common import grid_logits_to_rgb
from snakewm.train import load_checkpoint


@torch.no_grad()
def evaluate_model(cfg: Config, model_name: str, split: str = "test", horizons: tuple[int, ...] = (1, 4)) -> dict:
    device = resolve_device(cfg.device)
    stores = load_splits(cfg)
    model = load_checkpoint(cfg, model_name, device)
    report = {"model": model_name, "split": split, "horizons": {}}
    max_h = max(horizons)
    sampler = WindowSampler(stores[split], cfg.context, max_h, seed=cfg.seed + 123)
    n_batches = max(1, min(20, len(sampler.index) // cfg.batch_size))

    buckets = {h: {"food_p": [], "food_y": [], "col_p": [], "col_y": [], "boards": []} for h in horizons}

    for _ in range(n_batches):
        batch_np = sampler.sample(cfg.batch_size)
        batch = batch_to_torch(batch_np, device)
        latent = model.encode(batch["frames"], batch["past_actions"], grids=batch["grids"])
        ctx_grids = batch["grids"]
        for h in range(max_h):
            pred = model.imagine_step(latent, batch["actions"][:, h], grids=ctx_grids)
            if model_name != "copy_last":
                latent = pred["latent"]
            ctx_grids = torch.cat([ctx_grids[:, 1:], batch["future_grids"][:, h].unsqueeze(1)], dim=1)
            step = h + 1
            if step not in buckets:
                continue
            valid = batch_np["valid"][:, h] > 0.5
            if not valid.any():
                continue
            food_p = torch.sigmoid(pred["food_logit"]).cpu().numpy()[valid]
            col_p = torch.sigmoid(pred["collision_logit"]).cpu().numpy()[valid]
            buckets[step]["food_p"].append(food_p)
            buckets[step]["food_y"].append(batch_np["food"][:, h][valid])
            buckets[step]["col_p"].append(col_p)
            buckets[step]["col_y"].append(batch_np["collision"][:, h][valid])
            pred_grids = decode_grids(pred["grid_logits"], cfg.grid_size)[valid]
            pred_logits = pred["grid_logits"].detach().cpu().numpy()[valid]
            true_grids = batch_np["future_grids"][:, h][valid]
            for pg, tg, lg in zip(pred_grids, true_grids, pred_logits):
                buckets[step]["boards"].append(board_metrics(pg, tg, logits=lg))

    for h, bucket in buckets.items():
        food = (
            binary_scores(np.concatenate(bucket["food_p"]), np.concatenate(bucket["food_y"]))
            if bucket["food_p"]
            else {}
        )
        collision = (
            binary_scores(np.concatenate(bucket["col_p"]), np.concatenate(bucket["col_y"]))
            if bucket["col_p"]
            else {}
        )
        report["horizons"][str(h)] = {
            "board": mean_dict(bucket["boards"]),
            "food": food,
            "collision": collision,
            "n": len(bucket["boards"]),
        }

    out = resolve_path(cfg.output_dir) / cfg.name / model_name / f"eval_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


@torch.no_grad()
def save_open_loop_preview(cfg: Config, model_name: str, path: Path | None = None) -> Path:
    from PIL import Image

    device = resolve_device(cfg.device)
    stores = load_splits(cfg)
    model = load_checkpoint(cfg, model_name, device)
    sampler = WindowSampler(stores["test"], cfg.context, min(4, cfg.horizon_stage2), seed=0)
    batch_np = sampler.sample(1)
    batch = batch_to_torch(batch_np, device)
    latent = model.encode(batch["frames"], batch["past_actions"], grids=batch["grids"])
    tiles = [batch_np["frames"][0, -1].transpose(1, 2, 0)]
    ctx_grids = batch["grids"]
    for h in range(batch["actions"].shape[1]):
        pred = model.imagine_step(latent, batch["actions"][:, h], grids=ctx_grids)
        latent = pred["latent"]
        logits = pred["grid_logits"][0].detach().cpu().numpy()
        raw = logits.argmax(-1).reshape(cfg.grid_size, cfg.grid_size)
        from snakewm.metrics import legalize_grid
        from snakewm.render import render_grid

        board = legalize_grid(raw, logits)
        tiles.append(render_grid(board, cfg.image_size).astype("float32") / 255.0)
        tiles.append(batch_np["future_frames"][0, h].transpose(1, 2, 0))
        ctx_grids = torch.cat([ctx_grids[:, 1:], batch["future_grids"][:, h].unsqueeze(1)], dim=1)
    row_pred = np.concatenate([tiles[0]] + tiles[1::2], axis=1)
    row_true = np.concatenate([tiles[0]] + tiles[2::2], axis=1)
    canvas = np.concatenate([row_pred, row_true], axis=0)
    img = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    path = path or (resolve_path(cfg.output_dir) / cfg.name / model_name / "open_loop.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
