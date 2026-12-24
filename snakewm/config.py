"""Experiment configuration loaded from JSON with CLI overrides."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    name: str = "debug"
    seed: int = 7
    grid_size: int = 10
    image_size: int = 80
    max_steps: int = 48
    n_obstacles: int = 0
    context: int = 4
    embed_dim: int = 128
    n_heads: int = 4
    n_slots: int = 16
    n_dynamics_blocks: int = 4
    slot_competition: bool = False
    train_episodes: int = 48
    val_episodes: int = 12
    test_episodes: int = 12
    stress_episodes: int = 8
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.99
    train_steps_stage1: int = 200
    train_steps_stage2: int = 120
    horizon_stage1: int = 1
    horizon_stage2: int = 4
    scheduled_sampling: float = 0.3
    gamma: float = 0.97
    plan_horizon: int = 4
    plan_candidates: int = 32
    play_episodes: int = 6
    device: str = "auto"
    precision: str = "fp32"
    policy_mix: dict[str, float] = field(
        default_factory=lambda: {"random": 0.34, "food": 0.4, "survival": 0.26}
    )
    stress_policy_mix: dict[str, float] = field(
        default_factory=lambda: {"random": 0.7, "food": 0.15, "survival": 0.15}
    )
    lambda_z: float = 1.0
    lambda_x: float = 1.0
    lambda_f: float = 1.0
    lambda_c: float = 1.0
    lambda_v: float = 0.5
    lambda_reg: float = 0.05
    lambda_spawn: float = 0.5
    lambda_rgb: float = 0.1
    data_dir: str = "data"
    output_dir: str = "outputs"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def patch_size(self) -> int:
        return self.image_size // self.grid_size

    @property
    def n_patches(self) -> int:
        return self.grid_size * self.grid_size


SPLIT_SEED_BASE = {
    "train": 0,
    "val": 10_000,
    "test": 20_000,
    "stress": 30_000,
}


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    cfg = Config()
    if path is not None:
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(Config)}
        for key, value in raw.items():
            if key in known:
                setattr(cfg, key, value)
    for key, value in overrides.items():
        if value is None:
            continue
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
