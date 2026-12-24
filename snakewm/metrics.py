"""Evaluation metrics required by the acceptance tests."""

from __future__ import annotations

import numpy as np
import torch


def binary_scores(prob: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (prob >= threshold).astype(np.int32)
    target = target.astype(np.int32)
    tp = int(((pred == 1) & (target == 1)).sum())
    fp = int(((pred == 1) & (target == 0)).sum())
    fn = int(((pred == 0) & (target == 1)).sum())
    tn = int(((pred == 0) & (target == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    brier = float(np.mean((prob - target) ** 2))
    return {
        "precision": precision,
        "recall": recall,
        "brier": brier,
        "pr_auc": average_precision(prob, target),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support": int(target.sum()),
    }


def average_precision(prob: np.ndarray, target: np.ndarray) -> float:
    target = target.astype(np.int32)
    if target.sum() == 0:
        return 0.0
    order = np.argsort(-prob)
    target = target[order]
    tp = np.cumsum(target)
    fp = np.cumsum(1 - target)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / target.sum()
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[1.0], precision])
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz(precision, recall))


def head_position_from_logits(logits: np.ndarray) -> tuple[int, int]:
    idx = int(np.argmax(logits[:, 1]))
    width = int(np.sqrt(logits.shape[0]))
    return divmod(idx, width)


def legalize_grid(pred_grid: np.ndarray, logits: np.ndarray | None = None) -> np.ndarray:
    grid = np.array(pred_grid, copy=True)
    if logits is None:
        heads = np.argwhere(grid == 1)
        if len(heads) == 1:
            return grid
        logits_head = (grid == 2).astype(np.float32)
        idx = int(np.argmax(logits_head))
    else:
        idx = int(np.argmax(logits[:, 1]))
    grid[grid == 1] = 2
    r, c = divmod(idx, grid.shape[1])
    grid[r, c] = 1
    food_cells = np.argwhere(grid == 3)
    if logits is not None:
        food_scores = np.array(logits[:, 3], copy=True)
        occupied = (grid == 1) | (grid == 2) | (grid == 4)
        food_scores[occupied.reshape(-1)] = -1e9
        food_idx = int(np.argmax(food_scores))
        grid[grid == 3] = 0
        fr, fc = divmod(food_idx, grid.shape[1])
        if grid[fr, fc] == 0:
            grid[fr, fc] = 3
        elif len(food_cells) == 1 and grid[tuple(food_cells[0])] == 0:
            grid[tuple(food_cells[0])] = 3
    return grid


def board_metrics(pred_grid: np.ndarray, true_grid: np.ndarray, logits: np.ndarray | None = None) -> dict[str, float]:
    exact = float((pred_grid == true_grid).all())
    cell_acc = float((pred_grid == true_grid).mean())
    true_head = np.argwhere(true_grid == 1)
    if logits is not None:
        pred_head = np.array([head_position_from_logits(logits)])
    else:
        pred_head = np.argwhere(pred_grid == 1)
    if len(pred_head) == 1 and len(true_head) == 1:
        head_err = float(np.abs(pred_head[0] - true_head[0]).sum())
    else:
        head_err = float(pred_grid.shape[0] * 2)
    pred_body = pred_grid == 2
    true_body = true_grid == 2
    inter = np.logical_and(pred_body, true_body).sum()
    union = np.logical_or(pred_body, true_body).sum()
    body_iou = float(inter / union) if union else 1.0
    illegal = float(_illegal(pred_grid))
    return {
        "exact": exact,
        "cell_acc": cell_acc,
        "head_err": head_err,
        "body_iou": body_iou,
        "illegal": illegal,
    }


def _illegal(grid: np.ndarray) -> bool:
    heads = int((grid == 1).sum())
    food = int((grid == 3).sum())
    if heads != 1:
        return True
    if food > 1:
        return True
    return False


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


@torch.no_grad()
def decode_grids(logits: torch.Tensor, grid_size: int) -> np.ndarray:
    pred = logits.argmax(dim=-1).cpu().numpy()
    return pred.reshape(pred.shape[0], grid_size, grid_size)
