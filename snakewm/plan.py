"""Closed-loop play and receding-horizon model predictive control."""

from __future__ import annotations

import json
import time
from collections import deque

import numpy as np
import torch

from snakewm.config import Config, resolve_path
from snakewm.device import resolve_device
from snakewm.env import N_ACTIONS, SnakeEnv
from snakewm.models.common import grid_logits_to_rgb
from snakewm.policies import exact_planner_action, random_action
from snakewm.render import frames_to_tensor
from snakewm.train import load_checkpoint


class ObservationBuffer:
    def __init__(self, context: int):
        self.context = context
        self.frames: deque[np.ndarray] = deque(maxlen=context)
        self.actions: deque[int] = deque(maxlen=context)

    def reset(self, frame: np.ndarray) -> None:
        self.frames.clear()
        self.actions.clear()
        for _ in range(self.context):
            self.frames.append(frame)
        for _ in range(self.context):
            self.actions.append(1)

    def push(self, action: int, frame: np.ndarray) -> None:
        self.actions.append(action)
        self.frames.append(frame)

    def tensors(self, device):
        frames = np.stack(list(self.frames))[None]
        # past_actions aligned with frames: first is dummy, then action that produced each later frame
        past = [1] + list(self.actions)[-(self.context - 1) :]
        past_actions = np.asarray(past, dtype=np.int64)[None]
        frames_t = torch.from_numpy(frames_to_tensor(frames)).float().to(device)
        past_t = torch.from_numpy(past_actions).long().to(device)
        return frames_t, past_t


@torch.no_grad()
def mpc_action(model, cfg: Config, buf: ObservationBuffer, device, rng: np.random.Generator) -> tuple[int, dict]:
    frames, past = buf.tensors(device)
    latent = model.encode(frames, past)
    horizon = cfg.plan_horizon
    n_cand = cfg.plan_candidates
    candidates = rng.integers(0, N_ACTIONS, size=(n_cand, horizon), dtype=np.int64)
    # Always include constant-action templates.
    for a in range(N_ACTIONS):
        candidates[a] = a
    latents = latent.expand(n_cand, *latent.shape[1:]).contiguous()
    scores = torch.zeros(n_cand, device=device)
    q = torch.ones(n_cand, device=device)
    gamma = 1.0
    p_food_first = None
    for k in range(horizon):
        actions = torch.from_numpy(candidates[:, k]).long().to(device)
        pred = model.imagine_step(latents, actions)
        latents = pred["latent"]
        p_food = torch.sigmoid(pred["food_logit"])
        p_col = torch.sigmoid(pred["collision_logit"])
        p_stop = torch.sigmoid(pred["stop_logit"])
        if k == 0:
            p_food_first = p_food
        scores = scores + gamma * q * (p_food - p_col)
        q = q * (1.0 - p_stop)
        gamma *= cfg.gamma
    best = int(torch.argmax(scores).item())
    return int(candidates[best, 0]), {
        "best_score": float(scores[best].item()),
        "p_food": float(p_food_first[best].item()) if p_food_first is not None else 0.0,
    }


def play_policy(cfg: Config, policy: str, model_name: str | None = None, episodes: int | None = None) -> dict:
    device = resolve_device(cfg.device)
    model = None
    if policy == "mpc":
        if model_name is None:
            raise ValueError("mpc requires a model name")
        model = load_checkpoint(cfg, model_name, device)
    n = episodes or cfg.play_episodes
    rng = np.random.default_rng(cfg.seed + 777)
    rows = []
    t0 = time.perf_counter()
    for i in range(n):
        env = SnakeEnv(
            grid_size=cfg.grid_size,
            image_size=cfg.image_size,
            max_steps=cfg.max_steps,
            n_obstacles=cfg.n_obstacles,
            seed=20_000 + i,
        )
        obs = env.reset(seed=20_000 + i)
        buf = ObservationBuffer(cfg.context)
        buf.reset(obs.frame)
        food = 0
        collisions = 0
        steps = 0
        predicted_score = float(obs.score)
        while True:
            if policy == "random":
                action = random_action(rng)
                info = {}
            elif policy == "exact":
                action = exact_planner_action(env, rng)
                info = {}
            elif policy == "mpc":
                action, info = mpc_action(model, cfg, buf, device, rng)
                predicted_score += float(info.get("p_food", 0.0))
            else:
                raise ValueError(policy)
            step = env.step(action)
            buf.push(action, step.frame)
            food += step.food
            collisions += step.collision
            steps += 1
            if step.terminated or step.truncated:
                rows.append(
                    {
                        "food": food,
                        "score": step.score,
                        "predicted_score": predicted_score,
                        "steps": steps,
                        "collision": int(step.collision),
                        "truncated": int(step.truncated),
                    }
                )
                break
    elapsed = time.perf_counter() - t0
    summary = {
        "policy": policy,
        "model": model_name,
        "episodes": n,
        "avg_food": float(np.mean([r["food"] for r in rows])),
        "median_score": float(np.median([r["score"] for r in rows])),
        "avg_survival": float(np.mean([r["steps"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "seconds": elapsed,
        "latency_per_episode": elapsed / max(n, 1),
        "rows": rows,
    }
    tag = policy if model_name is None else f"{policy}_{model_name}"
    out = resolve_path(cfg.output_dir) / cfg.name / f"play_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return summary


@torch.no_grad()
def imagine_open_loop(cfg: Config, model_name: str, horizon: int = 8) -> dict:
    """Predict future states from one history with no observation correction."""
    device = resolve_device(cfg.device)
    model = load_checkpoint(cfg, model_name, device)
    env = SnakeEnv(cfg.grid_size, cfg.image_size, cfg.max_steps, cfg.n_obstacles, seed=21)
    obs = env.reset(seed=21)
    buf = ObservationBuffer(cfg.context)
    buf.reset(obs.frame)
    rng = np.random.default_rng(0)
    actions = [int(rng.integers(0, N_ACTIONS)) for _ in range(horizon)]
    frames, past = buf.tensors(device)
    latent = model.encode(frames, past)
    imagined = []
    real = []
    done = False
    for action in actions:
        pred = model.imagine_step(latent, torch.tensor([action], device=device))
        latent = pred["latent"]
        rgb = grid_logits_to_rgb(pred["grid_logits"], cfg.image_size, cfg.grid_size)[0]
        imagined.append(rgb.permute(1, 2, 0).cpu().numpy())
        if not done:
            step = env.step(action)
            real.append(step.frame.astype(np.float32) / 255.0)
            done = step.terminated or step.truncated
        else:
            real.append(np.zeros_like(real[-1]))
    return {"actions": actions, "imagined": imagined, "real": real}
