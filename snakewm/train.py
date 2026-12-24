"""Stage-wise world-model training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from snakewm.config import Config, resolve_path
from snakewm.dataset import WindowSampler, batch_to_torch, load_splits
from snakewm.device import autocast_dtype, resolve_device
from snakewm.losses import rollout_loss
from snakewm.models import build_model


def train_model(cfg: Config, model_name: str, steps: int | None = None) -> Path:
    device = resolve_device(cfg.device)
    stores = load_splits(cfg)
    model = build_model(model_name, cfg).to(device)
    if model_name == "copy_last":
        ckpt = _save(cfg, model_name, model, {"note": "copy_last is not trained"})
        print(f"copy_last requires no training; wrote {ckpt}")
        return ckpt

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    amp_dtype = autocast_dtype(device, cfg.precision)
    history = []

    stage_plan = [
        (1, cfg.horizon_stage1, cfg.train_steps_stage1 if steps is None else max(1, steps // 2)),
        (2, cfg.horizon_stage2, cfg.train_steps_stage2 if steps is None else max(1, steps - max(1, steps // 2))),
    ]
    if steps is not None and steps < 2:
        stage_plan = [(1, cfg.horizon_stage1, steps)]

    global_step = 0
    for stage, horizon, n_steps in stage_plan:
        sampler = WindowSampler(
            stores["train"], cfg.context, horizon, seed=cfg.seed + stage, oversample_rare=True
        )
        model.train()
        pbar = tqdm(range(n_steps), desc=f"train {model_name} stage {stage} H={horizon}")
        for _ in pbar:
            batch = batch_to_torch(sampler.sample(cfg.batch_size), device)
            ss = 0.0 if stage == 1 else cfg.scheduled_sampling
            opt.zero_grad(set_to_none=True)
            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    parts = rollout_loss(cfg, model, batch, horizon, ss)
                    loss = parts["loss"]
            else:
                parts = rollout_loss(cfg, model, batch, horizon, ss)
                loss = parts["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if hasattr(model, "update_ema"):
                model.update_ema(cfg.ema_decay)
            global_step += 1
            row = {k: float(v.detach().cpu()) for k, v in parts.items() if k != "pred"}
            row.update({"step": global_step, "stage": stage, "horizon": horizon})
            history.append(row)
            if global_step % 20 == 0 or global_step == 1:
                pbar.set_postfix(loss=f"{row['loss']:.3f}", x=f"{row['x']:.3f}")

    ckpt = _save(
        cfg,
        model_name,
        model,
        {
            "history_tail": history[-20:],
            "params": int(model.n_params()) if hasattr(model, "n_params") else None,
            "device": str(device),
        },
    )
    log_path = ckpt.with_suffix(".json")
    log_path.write_text(json.dumps({"history": history, "config": cfg.to_dict()}, indent=2))
    print(f"saved {ckpt}")
    return ckpt


def load_checkpoint(cfg: Config, model_name: str, device: torch.device):
    model = build_model(model_name, cfg).to(device)
    path = checkpoint_path(cfg, model_name)
    if path.exists() and model_name != "copy_last":
        payload = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
    model.eval()
    return model


def checkpoint_path(cfg: Config, model_name: str) -> Path:
    return resolve_path(cfg.output_dir) / cfg.name / model_name / "ckpt.pt"


def _save(cfg: Config, model_name: str, model, extra: dict) -> Path:
    path = checkpoint_path(cfg, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "extra": extra, "name": model_name}, path)
    return path
