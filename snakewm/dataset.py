"""Episode generation, storage, and window sampling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from snakewm.config import SPLIT_SEED_BASE, Config, resolve_path
from snakewm.env import SnakeEnv
from snakewm.policies import act, choose_policy_name
from snakewm.render import frames_to_tensor


@dataclass
class Episode:
    episode_id: int
    seed: int
    policy: str
    frames: np.ndarray  # [T+1, H, W, 3]
    grids: np.ndarray  # [T+1, G, G]
    actions: np.ndarray  # [T]
    food: np.ndarray
    collision: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    score: np.ndarray  # score after each step, length T
    returns: np.ndarray


class EpisodeStore:
    def __init__(self, episodes: list[Episode]):
        self.episodes = episodes

    def __len__(self) -> int:
        return len(self.episodes)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n": np.array([len(self.episodes)], dtype=np.int32),
        }
        meta = []
        for i, ep in enumerate(self.episodes):
            payload[f"frames_{i}"] = ep.frames
            payload[f"grids_{i}"] = ep.grids.astype(np.uint8)
            payload[f"actions_{i}"] = ep.actions.astype(np.int16)
            payload[f"food_{i}"] = ep.food.astype(np.uint8)
            payload[f"collision_{i}"] = ep.collision.astype(np.uint8)
            payload[f"reward_{i}"] = ep.reward.astype(np.float32)
            payload[f"terminated_{i}"] = ep.terminated.astype(np.uint8)
            payload[f"truncated_{i}"] = ep.truncated.astype(np.uint8)
            payload[f"score_{i}"] = ep.score.astype(np.int16)
            payload[f"returns_{i}"] = ep.returns.astype(np.float32)
            meta.append(
                {
                    "episode_id": ep.episode_id,
                    "seed": ep.seed,
                    "policy": ep.policy,
                    "length": int(ep.actions.shape[0]),
                }
            )
        np.savez_compressed(path, **payload)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "EpisodeStore":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(path.with_suffix(".json").read_text())
        episodes = []
        for i, info in enumerate(meta):
            episodes.append(
                Episode(
                    episode_id=int(info["episode_id"]),
                    seed=int(info["seed"]),
                    policy=str(info["policy"]),
                    frames=data[f"frames_{i}"],
                    grids=data[f"grids_{i}"].astype(np.int64),
                    actions=data[f"actions_{i}"].astype(np.int64),
                    food=data[f"food_{i}"].astype(np.int64),
                    collision=data[f"collision_{i}"].astype(np.int64),
                    reward=data[f"reward_{i}"].astype(np.float32),
                    terminated=data[f"terminated_{i}"].astype(np.int64),
                    truncated=data[f"truncated_{i}"].astype(np.int64),
                    score=data[f"score_{i}"].astype(np.int64),
                    returns=data[f"returns_{i}"].astype(np.float32),
                )
            )
        return cls(episodes)


def generate_split(cfg: Config, split: str) -> EpisodeStore:
    n = {
        "train": cfg.train_episodes,
        "val": cfg.val_episodes,
        "test": cfg.test_episodes,
        "stress": cfg.stress_episodes,
    }[split]
    mix = cfg.stress_policy_mix if split == "stress" else cfg.policy_mix
    n_obstacles = cfg.n_obstacles + (1 if split == "stress" else 0)
    base = SPLIT_SEED_BASE[split]
    episodes: list[Episode] = []
    rng = np.random.default_rng(cfg.seed + base)
    for i in tqdm(range(n), desc=f"generate {split}"):
        seed = base + i
        policy = choose_policy_name(rng, mix)
        episodes.append(
            rollout_episode(
                cfg,
                episode_id=base + i,
                seed=seed,
                policy=policy,
                policy_rng=np.random.default_rng(seed + 99),
                n_obstacles=n_obstacles,
            )
        )
    return EpisodeStore(episodes)


def rollout_episode(
    cfg: Config,
    episode_id: int,
    seed: int,
    policy: str,
    policy_rng: np.random.Generator,
    n_obstacles: int | None = None,
) -> Episode:
    env = SnakeEnv(
        grid_size=cfg.grid_size,
        image_size=cfg.image_size,
        max_steps=cfg.max_steps,
        n_obstacles=cfg.n_obstacles if n_obstacles is None else n_obstacles,
        seed=seed,
    )
    obs = env.reset(seed=seed)
    frames = [obs.frame]
    grids = [obs.grid]
    actions, food, collision, reward = [], [], [], []
    terminated, truncated, scores = [], [], []
    while True:
        action = act(env, policy, policy_rng)
        step = env.step(action)
        actions.append(action)
        food.append(step.food)
        collision.append(step.collision)
        reward.append(step.reward)
        terminated.append(int(step.terminated))
        truncated.append(int(step.truncated))
        scores.append(step.score)
        frames.append(step.frame)
        grids.append(step.grid)
        if step.terminated or step.truncated:
            break
    rewards = np.asarray(reward, dtype=np.float32)
    returns = discounted_returns(rewards, cfg.gamma)
    return Episode(
        episode_id=episode_id,
        seed=seed,
        policy=policy,
        frames=np.stack(frames),
        grids=np.stack(grids),
        actions=np.asarray(actions, dtype=np.int64),
        food=np.asarray(food, dtype=np.int64),
        collision=np.asarray(collision, dtype=np.int64),
        reward=rewards,
        terminated=np.asarray(terminated, dtype=np.int64),
        truncated=np.asarray(truncated, dtype=np.int64),
        score=np.asarray(scores, dtype=np.int64),
        returns=returns,
    )


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        out[t] = running
    return out


def generate_all(cfg: Config) -> dict[str, Path]:
    data_dir = resolve_path(cfg.data_dir) / cfg.name
    paths = {}
    for split in ("train", "val", "test", "stress"):
        store = generate_split(cfg, split)
        path = data_dir / f"{split}.npz"
        store.save(path)
        paths[split] = path
        n_trans = sum(len(ep.actions) for ep in store.episodes)
        print(f"{split}: {len(store)} episodes, {n_trans} transitions -> {path}")
    return paths


def load_splits(cfg: Config) -> dict[str, EpisodeStore]:
    data_dir = resolve_path(cfg.data_dir) / cfg.name
    stores = {}
    for split in ("train", "val", "test", "stress"):
        path = data_dir / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run generate first.")
        stores[split] = EpisodeStore.load(path)
    return stores


class WindowSampler:
    """Sample context windows plus a future horizon from whole episodes."""

    def __init__(
        self,
        store: EpisodeStore,
        context: int,
        horizon: int,
        seed: int = 0,
        oversample_rare: bool = False,
    ):
        self.store = store
        self.context = context
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.oversample_rare = oversample_rare
        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(store.episodes):
            # t is the current step index; need frames up to t+horizon.
            max_t = len(ep.actions) - 1
            for t in range(max_t + 1):
                self.index.append((ei, t))
        self.rare_index = []
        for ei, ep in enumerate(store.episodes):
            for t, (food, collision) in enumerate(zip(ep.food, ep.collision)):
                if food or collision:
                    self.rare_index.append((ei, t))

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        picks = []
        rare = self.rare_index if self.oversample_rare and self.rare_index else self.index
        for i in range(batch_size):
            pool = rare if (self.oversample_rare and i < max(1, batch_size // 4) and rare) else self.index
            picks.append(pool[int(self.rng.integers(0, len(pool)))])
        return self.collate(picks)

    def collate(self, picks: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        ctx = self.context
        horizon = self.horizon
        frames, past_actions, grids = [], [], []
        actions, future_frames, future_grids = [], [], []
        food, collision, reward, terminated, truncated, returns = [], [], [], [], [], []
        valid = []
        scores = []
        spawn_target, spawn_mask, valid_cells = [], [], []

        for ei, t in picks:
            ep = self.store.episodes[ei]
            length = len(ep.actions)
            ctx_frames = []
            ctx_grids = []
            ctx_past = []
            for k in range(ctx):
                idx = t - (ctx - 1 - k)
                src = 0 if idx < 0 else idx
                ctx_frames.append(ep.frames[src])
                ctx_grids.append(ep.grids[src])
                if k == 0:
                    ctx_past.append(1)  # dummy straight; ignored by mask
                else:
                    prev_t = t - (ctx - k)
                    ctx_past.append(int(ep.actions[prev_t]) if prev_t >= 0 else 1)
            frames.append(np.stack(ctx_frames))
            grids.append(np.stack(ctx_grids))
            past_actions.append(np.asarray(ctx_past, dtype=np.int64))

            fut_a, fut_f, fut_g = [], [], []
            fut_food, fut_col, fut_rew = [], [], []
            fut_term, fut_trunc, fut_ret, fut_valid = [], [], [], []
            fut_score = []
            fut_spawn, fut_spawn_mask, fut_valid_cells = [], [], []
            alive = True
            for h in range(horizon):
                step_t = t + h
                if (not alive) or step_t >= length:
                    # Repeat last available labels; mask the loss.
                    last_frame = ep.frames[min(step_t, length)]
                    last_grid = ep.grids[min(step_t, length)]
                    fut_f.append(last_frame)
                    fut_g.append(last_grid)
                    fut_a.append(1)
                    fut_food.append(0)
                    fut_col.append(0)
                    fut_rew.append(0.0)
                    fut_term.append(1)
                    fut_trunc.append(0)
                    fut_ret.append(0.0)
                    fut_valid.append(0.0)
                    fut_score.append(int(ep.score[min(step_t, length - 1)]))
                    fut_spawn.append(0)
                    fut_spawn_mask.append(0.0)
                    fut_valid_cells.append(np.ones(ep.grids.shape[-1] ** 2, dtype=np.float32))
                    continue
                fut_a.append(int(ep.actions[step_t]))
                fut_f.append(ep.frames[step_t + 1])
                fut_g.append(ep.grids[step_t + 1])
                fut_food.append(int(ep.food[step_t]))
                fut_col.append(int(ep.collision[step_t]))
                fut_rew.append(float(ep.reward[step_t]))
                fut_term.append(int(ep.terminated[step_t]))
                fut_trunc.append(int(ep.truncated[step_t]))
                fut_ret.append(float(ep.returns[step_t]))
                fut_valid.append(1.0)
                fut_score.append(int(ep.score[step_t]))
                spawn_idx, mask, cells = _spawn_labels(ep, step_t)
                fut_spawn.append(spawn_idx)
                fut_spawn_mask.append(mask)
                fut_valid_cells.append(cells)
                if ep.terminated[step_t] or ep.truncated[step_t]:
                    alive = False
            actions.append(np.asarray(fut_a, dtype=np.int64))
            future_frames.append(np.stack(fut_f))
            future_grids.append(np.stack(fut_g))
            food.append(np.asarray(fut_food, dtype=np.float32))
            collision.append(np.asarray(fut_col, dtype=np.float32))
            reward.append(np.asarray(fut_rew, dtype=np.float32))
            terminated.append(np.asarray(fut_term, dtype=np.float32))
            truncated.append(np.asarray(fut_trunc, dtype=np.float32))
            returns.append(np.asarray(fut_ret, dtype=np.float32))
            valid.append(np.asarray(fut_valid, dtype=np.float32))
            scores.append(np.asarray(fut_score, dtype=np.int64))
            spawn_target.append(np.asarray(fut_spawn, dtype=np.int64))
            spawn_mask.append(np.asarray(fut_spawn_mask, dtype=np.float32))
            valid_cells.append(np.stack(fut_valid_cells))

        batch = {
            "frames": frames_to_tensor(np.stack(frames)),
            "grids": np.stack(grids),
            "past_actions": np.stack(past_actions),
            "actions": np.stack(actions),
            "future_frames": frames_to_tensor(np.stack(future_frames)),
            "future_grids": np.stack(future_grids),
            "food": np.stack(food),
            "collision": np.stack(collision),
            "reward": np.stack(reward),
            "terminated": np.stack(terminated),
            "truncated": np.stack(truncated),
            "returns": np.stack(returns),
            "valid": np.stack(valid),
            "score": np.stack(scores),
            "spawn_target": np.stack(spawn_target),
            "spawn_mask": np.stack(spawn_mask),
            "valid_cells": np.stack(valid_cells),
        }
        return batch


def _spawn_labels(ep: Episode, t: int) -> tuple[int, float, np.ndarray]:
    grid_size = ep.grids.shape[-1]
    next_grid = ep.grids[t + 1]
    # After a collection the new food occupies its cell, so food cells stay valid targets.
    blocked = (next_grid != 0) & (next_grid != 3)
    valid_cells = (~blocked).astype(np.float32).reshape(-1)
    if ep.food[t] != 1:
        return 0, 0.0, valid_cells
    food_cells = np.argwhere(next_grid == 3)
    if len(food_cells) == 0:
        return 0, 0.0, valid_cells
    r, c = food_cells[0]
    return int(r * grid_size + c), 1.0, valid_cells


def batch_to_torch(batch: dict[str, np.ndarray], device) -> dict:
    import torch

    out = {}
    long_keys = {"past_actions", "actions", "grids", "future_grids", "spawn_target", "score"}
    for key, value in batch.items():
        tensor = torch.from_numpy(np.ascontiguousarray(value))
        if key in long_keys:
            tensor = tensor.long()
        else:
            tensor = tensor.float()
        out[key] = tensor.to(device)
    return out
