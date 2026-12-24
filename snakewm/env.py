"""Seeded Snake-like grid environment with relative actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from snakewm.render import BODY, EMPTY, FOOD, HEAD, OBSTACLE, render_grid

# Absolute headings.
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DELTAS = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}

# Relative actions. Direct reversal is impossible.
TURN_LEFT, STRAIGHT, TURN_RIGHT = 0, 1, 2
N_ACTIONS = 3
ACTION_NAMES = ("left", "straight", "right")


def turn(heading: int, action: int) -> int:
    if action == TURN_LEFT:
        return (heading - 1) % 4
    if action == TURN_RIGHT:
        return (heading + 1) % 4
    return heading


@dataclass
class StepResult:
    frame: np.ndarray
    grid: np.ndarray
    reward: float
    food: int
    collision: int
    terminated: bool
    truncated: bool
    score: int
    info: dict[str, Any]


class SnakeEnv:
    """Original 10x10 Snake used as the world-model training environment.

    The simulator owns movement, collisions, food respawn and the real score.
    The learned model never writes the scoreboard.
    """

    def __init__(
        self,
        grid_size: int = 10,
        image_size: int = 80,
        max_steps: int = 200,
        n_obstacles: int = 0,
        seed: int | None = None,
    ) -> None:
        self.grid_size = grid_size
        self.image_size = image_size
        self.max_steps = max_steps
        self.n_obstacles = n_obstacles
        self.rng = np.random.default_rng(seed)
        self.body: deque[tuple[int, int]] = deque()
        self.heading = RIGHT
        self.food: tuple[int, int] | None = None
        self.obstacles: set[tuple[int, int]] = set()
        self.score = 0
        self.steps = 0
        self.done = False

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> StepResult:
        if seed is not None:
            self.seed(seed)
        self.score = 0
        self.steps = 0
        self.done = False
        self.heading = int(self.rng.integers(0, 4))
        self.obstacles = set()
        self.body = deque()

        mid = self.grid_size // 2
        start = (mid, mid)
        dr, dc = DELTAS[self.heading]
        # Length-3 snake pointing along heading; head is first.
        cells = [
            start,
            (start[0] - dr, start[1] - dc),
            (start[0] - 2 * dr, start[1] - 2 * dc),
        ]
        if not all(self._in_bounds(p) for p in cells):
            # Fall back to a centered east-facing snake.
            self.heading = RIGHT
            cells = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]
        self.body = deque(cells)
        occupied = set(self.body)

        free = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in occupied
        ]
        self.rng.shuffle(free)
        n_obs = min(self.n_obstacles, max(0, len(free) - 1))
        self.obstacles = set(free[:n_obs])
        occupied |= self.obstacles
        self.food = self._spawn_food(occupied)
        return self._observe(reward=0.0, food=0, collision=0, terminated=False, truncated=False)

    def step(self, action: int) -> StepResult:
        if self.done:
            raise RuntimeError("Episode already finished; call reset().")
        if action not in (TURN_LEFT, STRAIGHT, TURN_RIGHT):
            raise ValueError(f"Invalid action {action}")

        self.steps += 1
        self.heading = turn(self.heading, int(action))
        dr, dc = DELTAS[self.heading]
        head_r, head_c = self.body[0]
        new_head = (head_r + dr, head_c + dc)

        will_grow = self.food is not None and new_head == self.food
        tail = self.body[-1]
        hits_wall = not self._in_bounds(new_head)
        hits_obstacle = new_head in self.obstacles
        hits_body = new_head in self.body and not (new_head == tail and not will_grow)
        collision = int(hits_wall or hits_obstacle or hits_body)

        if collision:
            self.done = True
            return self._observe(
                reward=-1.0,
                food=0,
                collision=1,
                terminated=True,
                truncated=False,
            )

        self.body.appendleft(new_head)
        food_event = 0
        reward = 0.0
        terminated = False
        if will_grow:
            food_event = 1
            reward = 1.0
            self.score += 1
            occupied = set(self.body) | self.obstacles
            self.food = self._spawn_food(occupied)
            if self.food is None:
                terminated = True
                self.done = True
        else:
            self.body.pop()

        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated:
            self.done = True
        return self._observe(
            reward=reward,
            food=food_event,
            collision=0,
            terminated=terminated,
            truncated=truncated,
        )

    def grid(self) -> np.ndarray:
        g = np.zeros((self.grid_size, self.grid_size), dtype=np.int64)
        for r, c in self.obstacles:
            g[r, c] = OBSTACLE
        if self.food is not None:
            g[self.food] = FOOD
        for i, (r, c) in enumerate(self.body):
            g[r, c] = HEAD if i == 0 else BODY
        return g

    def frame(self) -> np.ndarray:
        return render_grid(self.grid(), self.image_size)

    def clone_state(self) -> dict[str, Any]:
        return {
            "body": list(self.body),
            "heading": self.heading,
            "food": self.food,
            "obstacles": set(self.obstacles),
            "score": self.score,
            "steps": self.steps,
            "done": self.done,
            "rng": self.rng.bit_generator.state,
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.body = deque(tuple(p) for p in state["body"])
        self.heading = int(state["heading"])
        self.food = None if state["food"] is None else tuple(state["food"])
        self.obstacles = set(tuple(p) for p in state["obstacles"])
        self.score = int(state["score"])
        self.steps = int(state["steps"])
        self.done = bool(state["done"])
        self.rng.bit_generator.state = state["rng"]

    def legal_mask_from_state(self) -> np.ndarray:
        """Privileged one-step survival mask. Data collection only."""
        mask = np.zeros(N_ACTIONS, dtype=np.bool_)
        snapshot = self.clone_state()
        for action in range(N_ACTIONS):
            self.restore_state(snapshot)
            result = self.step(action)
            mask[action] = result.collision == 0
        self.restore_state(snapshot)
        return mask

    def _observe(
        self,
        reward: float,
        food: int,
        collision: int,
        terminated: bool,
        truncated: bool,
    ) -> StepResult:
        grid = self.grid()
        return StepResult(
            frame=render_grid(grid, self.image_size),
            grid=grid,
            reward=reward,
            food=food,
            collision=collision,
            terminated=terminated,
            truncated=truncated,
            score=self.score,
            info={
                "heading": self.heading,
                "length": len(self.body),
                "steps": self.steps,
                "food_pos": self.food,
                "head": self.body[0],
            },
        )

    def _in_bounds(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def _spawn_food(self, occupied: set[tuple[int, int]]) -> tuple[int, int] | None:
        free = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in occupied
        ]
        if not free:
            return None
        idx = int(self.rng.integers(0, len(free)))
        return free[idx]


def copy_env(env: SnakeEnv) -> SnakeEnv:
    clone = SnakeEnv(
        grid_size=env.grid_size,
        image_size=env.image_size,
        max_steps=env.max_steps,
        n_obstacles=env.n_obstacles,
    )
    clone.restore_state(env.clone_state())
    return clone
