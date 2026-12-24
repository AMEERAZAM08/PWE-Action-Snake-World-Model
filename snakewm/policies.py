"""Data-collection policies. These may read simulator state; the model may not."""

from __future__ import annotations

from collections import deque

import numpy as np

from snakewm.env import DELTAS, N_ACTIONS, STRAIGHT, SnakeEnv, turn


def choose_policy_name(rng: np.random.Generator, mix: dict[str, float]) -> str:
    names = list(mix.keys())
    probs = np.array([mix[n] for n in names], dtype=np.float64)
    probs = probs / probs.sum()
    return str(rng.choice(names, p=probs))


def act(env: SnakeEnv, name: str, rng: np.random.Generator) -> int:
    if name == "random":
        return int(rng.integers(0, N_ACTIONS))
    if name == "food":
        return food_seeking(env, rng)
    if name == "survival":
        return survival(env, rng)
    raise ValueError(f"Unknown policy {name}")


def food_seeking(env: SnakeEnv, rng: np.random.Generator) -> int:
    safe = []
    snapshot = env.clone_state()
    food = env.food
    for action in range(N_ACTIONS):
        env.restore_state(snapshot)
        result = env.step(action)
        if result.collision:
            continue
        head = env.body[0]
        dist = 0 if food is None else abs(head[0] - food[0]) + abs(head[1] - food[1])
        safe.append((dist, action))
    env.restore_state(snapshot)
    if not safe:
        return int(rng.integers(0, N_ACTIONS))
    best = min(d for d, _ in safe)
    candidates = [a for d, a in safe if d == best]
    return int(rng.choice(candidates))


def survival(env: SnakeEnv, rng: np.random.Generator) -> int:
    scored = []
    snapshot = env.clone_state()
    for action in range(N_ACTIONS):
        env.restore_state(snapshot)
        result = env.step(action)
        if result.collision:
            scored.append((-1, action))
            continue
        space = _free_space(env)
        food_bonus = 2 if result.food else 0
        scored.append((space + food_bonus, action))
    env.restore_state(snapshot)
    best = max(s for s, _ in scored)
    if best < 0:
        return int(rng.integers(0, N_ACTIONS))
    candidates = [a for s, a in scored if s == best]
    # Occasionally take a food-seeking move so long-body episodes still eat.
    if rng.random() < 0.25:
        return food_seeking(env, rng)
    return int(rng.choice(candidates))


def _free_space(env: SnakeEnv) -> int:
    occupied = set(env.body) | env.obstacles
    start = env.body[0]
    seen = {start}
    q = deque([start])
    free = 0
    while q:
        r, c = q.popleft()
        for dr, dc in DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < env.grid_size and 0 <= nc < env.grid_size):
                continue
            if (nr, nc) in seen or (nr, nc) in occupied:
                continue
            seen.add((nr, nc))
            q.append((nr, nc))
            free += 1
    return free


def exact_planner_action(env: SnakeEnv, rng: np.random.Generator | None = None) -> int:
    """Upper-reference planner with true rules. Never used as the learned simulator."""
    snapshot = env.clone_state()
    best_action = STRAIGHT
    best_key = None
    for action in range(N_ACTIONS):
        env.restore_state(snapshot)
        result = env.step(action)
        if result.collision:
            key = (-1, -999, 0)
        else:
            dist = 0
            if env.food is not None:
                hr, hc = env.body[0]
                dist = abs(hr - env.food[0]) + abs(hc - env.food[1])
            key = (1, result.food, _free_space(env), -dist)
        if best_key is None or key > best_key:
            best_key = key
            best_action = action
    env.restore_state(snapshot)
    if best_key is not None and best_key[0] < 0 and rng is not None:
        return int(rng.integers(0, N_ACTIONS))
    return int(best_action)


def random_action(rng: np.random.Generator) -> int:
    return int(rng.integers(0, N_ACTIONS))


# Imported by tests that want a one-step lookahead clone.
__all__ = [
    "act",
    "choose_policy_name",
    "exact_planner_action",
    "food_seeking",
    "random_action",
    "survival",
    "turn",
]
