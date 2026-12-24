"""Render a 10x10 Snake board to an 80x80 RGB image and decode it back."""

from __future__ import annotations

import numpy as np

EMPTY, HEAD, BODY, FOOD, OBSTACLE = 0, 1, 2, 3, 4
N_CELL_TYPES = 5
CELL_NAMES = ("empty", "head", "body", "food", "obstacle")

PALETTE = np.array(
    [
        [18, 18, 22],
        [240, 220, 70],
        [50, 180, 80],
        [220, 50, 50],
        [120, 120, 130],
    ],
    dtype=np.uint8,
)


def render_grid(grid: np.ndarray, image_size: int = 80) -> np.ndarray:
    grid = np.asarray(grid, dtype=np.int64)
    g = grid.shape[0]
    cell = image_size // g
    img = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    for r in range(g):
        for c in range(g):
            color = PALETTE[int(grid[r, c])]
            img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = color
    return img


def decode_image(image: np.ndarray, grid_size: int = 10) -> np.ndarray:
    """Nearest-palette decode of cell centers. Used only for inspection."""
    image = np.asarray(image)
    cell = image.shape[0] // grid_size
    grid = np.zeros((grid_size, grid_size), dtype=np.int64)
    palette = PALETTE.astype(np.int16)
    for r in range(grid_size):
        for c in range(grid_size):
            patch = image[
                r * cell : (r + 1) * cell,
                c * cell : (c + 1) * cell,
            ]
            mean = patch.reshape(-1, 3).mean(axis=0)
            dist = ((palette - mean) ** 2).sum(axis=1)
            grid[r, c] = int(dist.argmin())
    return grid


def frames_to_tensor(frames: np.ndarray) -> np.ndarray:
    """uint8 [..., H, W, 3] -> float32 [..., 3, H, W] in [0, 1]."""
    x = np.asarray(frames, dtype=np.float32) / 255.0
    if x.ndim == 3:
        return np.transpose(x, (2, 0, 1))
    return np.transpose(x, (0, 1, 4, 2, 3)) if x.ndim == 5 else np.transpose(x, (0, 3, 1, 2))
