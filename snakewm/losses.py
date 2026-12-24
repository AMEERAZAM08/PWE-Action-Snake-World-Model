"""Combined world-model objective from the spec."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from snakewm.models.common import grid_logits_to_rgb


# Empty cells dominate a 10x10 board, so unweighted CE collapses to blank grids.
CELL_WEIGHTS = (0.35, 6.0, 3.0, 6.0, 3.0)
FOOD_POS_WEIGHT = 8.0
COLLISION_POS_WEIGHT = 12.0


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.dim() < value.dim():
        mask = mask.unsqueeze(-1)
    denom = mask.sum().clamp_min(1.0)
    return (value * mask).sum() / denom


def binary_brier(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mean((prob - target) ** 2, mask)


def variance_floor(latent: torch.Tensor, floor: float = 1.0) -> torch.Tensor:
    flat = latent.reshape(latent.size(0), -1)
    std = flat.std(dim=0)
    return F.relu(floor - std).mean()


def _board_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    like: torch.Tensor,
    reduce: bool = True,
) -> torch.Tensor:
    weights = like.new_tensor(CELL_WEIGHTS)
    ce = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target.reshape(-1),
        weight=weights,
        reduction="none",
    ).view(target.size(0), -1).mean(dim=-1)
    head_ce = F.cross_entropy(
        logits[:, :, 1],
        (target == 1).float().argmax(dim=-1),
        reduction="none",
    )
    food_present = (target == 3).any(dim=-1).float()
    food_nll = F.cross_entropy(
        logits[:, :, 3],
        (target == 3).float().argmax(dim=-1),
        reduction="none",
    ) * food_present
    body = F.binary_cross_entropy_with_logits(
        logits[:, :, 2],
        (target == 2).float(),
        reduction="none",
    ).mean(dim=-1)
    loss = ce + head_ce + food_nll + body
    return loss.mean() if reduce else loss


def spawn_nll(logits: torch.Tensor, target: torch.Tensor, valid_cells: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(valid_cells < 0.5, -1e4)
    log_prob = F.log_softmax(masked_logits, dim=-1)
    nll = -log_prob.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return masked_mean(nll, mask)


def rollout_loss(cfg, model, batch: dict, horizon: int, scheduled_sampling: float) -> dict[str, torch.Tensor]:
    frames = batch["frames"]
    past_actions = batch["past_actions"]
    grids = batch["grids"]
    latent = model.encode(frames, past_actions, grids=grids)

    ctx_frames = frames
    ctx_past = past_actions
    ctx_grids = grids

    totals = {
        "z": frames.new_zeros(()),
        "x": frames.new_zeros(()),
        "f": frames.new_zeros(()),
        "c": frames.new_zeros(()),
        "v": frames.new_zeros(()),
        "spawn": frames.new_zeros(()),
        "rgb": frames.new_zeros(()),
        "reg": frames.new_zeros(()),
    }
    # Force the encoder latent to keep the current board, including the unique head/food.
    recon = frames.new_zeros(())
    if hasattr(model, "decode_grid"):
        current_target = grids[:, -1].reshape(frames.size(0), -1)
        current_logits = model.decode_grid(latent, grids=grids)
        recon = _board_loss(current_logits, current_target, frames)
    steps = 0
    last_pred = None

    for h in range(horizon):
        action = batch["actions"][:, h]
        pred = model.imagine_step(latent, action, grids=ctx_grids)
        last_pred = pred
        mask = batch["valid"][:, h]
        if mask.sum() < 1:
            break

        next_frames = _shift_frames(ctx_frames, batch["future_frames"][:, h])
        next_past = _shift_actions(ctx_past, action)
        next_grids = _shift_grids(ctx_grids, batch["future_grids"][:, h])

        if hasattr(model, "target_encode"):
            with torch.no_grad():
                target_z = model.target_encode(next_frames, next_past, grids=next_grids)
            z_err = (pred["latent"] - target_z).pow(2).mean(dim=tuple(range(1, pred["latent"].dim())))
            totals["z"] = totals["z"] + masked_mean(z_err, mask)

        grid_target = batch["future_grids"][:, h].reshape(frames.size(0), -1)
        totals["x"] = totals["x"] + masked_mean(
            _board_loss(pred["grid_logits"], grid_target, frames, reduce=False),
            mask,
        )

        food_pos = frames.new_tensor(FOOD_POS_WEIGHT)
        col_pos = frames.new_tensor(COLLISION_POS_WEIGHT)
        totals["f"] = totals["f"] + masked_mean(
            F.binary_cross_entropy_with_logits(
                pred["food_logit"], batch["food"][:, h], pos_weight=food_pos, reduction="none"
            ),
            mask,
        )
        totals["c"] = totals["c"] + masked_mean(
            F.binary_cross_entropy_with_logits(
                pred["collision_logit"],
                batch["collision"][:, h],
                pos_weight=col_pos,
                reduction="none",
            ),
            mask,
        )
        totals["v"] = totals["v"] + masked_mean(
            F.huber_loss(pred["value"], batch["returns"][:, h], reduction="none"),
            mask,
        )
        totals["spawn"] = totals["spawn"] + spawn_nll(
            pred["spawn_logits"],
            batch["spawn_target"][:, h],
            batch["valid_cells"][:, h],
            batch["spawn_mask"][:, h] * mask,
        )
        rgb = grid_logits_to_rgb(pred["grid_logits"], cfg.image_size, cfg.grid_size)
        rgb_err = (rgb - batch["future_frames"][:, h]).pow(2).mean(dim=(1, 2, 3))
        totals["rgb"] = totals["rgb"] + masked_mean(rgb_err, mask)

        totals["reg"] = totals["reg"] + variance_floor(pred["latent"])
        if hasattr(model, "slot_diversity"):
            totals["reg"] = totals["reg"] + model.slot_diversity(pred["latent"])

        steps += 1
        use_pred = scheduled_sampling > 0 and torch.rand(()) < scheduled_sampling
        if use_pred and h + 1 < horizon:
            latent = pred["latent"]
            ctx_frames, ctx_past, ctx_grids = next_frames, next_past, next_grids
        else:
            latent = model.encode(next_frames, next_past, grids=next_grids)
            ctx_frames, ctx_past, ctx_grids = next_frames, next_past, next_grids

    steps = max(steps, 1)
    parts = {k: v / steps for k, v in totals.items()}
    parts["x"] = parts["x"] + recon
    loss = (
        cfg.lambda_z * parts["z"]
        + cfg.lambda_x * parts["x"]
        + cfg.lambda_f * parts["f"]
        + cfg.lambda_c * parts["c"]
        + cfg.lambda_v * parts["v"]
        + cfg.lambda_spawn * parts["spawn"]
        + cfg.lambda_rgb * parts["rgb"]
        + cfg.lambda_reg * parts["reg"]
    )
    parts["loss"] = loss
    parts["pred"] = last_pred
    return parts


def _shift_frames(ctx: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    return torch.cat([ctx[:, 1:], nxt.unsqueeze(1)], dim=1)


def _shift_actions(past: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return torch.cat([past[:, 1:], action.unsqueeze(1)], dim=1)


def _shift_grids(ctx: torch.Tensor, nxt: torch.Tensor) -> torch.Tensor:
    return torch.cat([ctx[:, 1:], nxt.unsqueeze(1)], dim=1)
