"""Interactive inference session for the Snake world model UI."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import torch
from PIL import Image

from snakewm.config import Config, resolve_path
from snakewm.device import resolve_device
from snakewm.env import ACTION_NAMES, N_ACTIONS, SnakeEnv
from snakewm.metrics import board_metrics, legalize_grid
from snakewm.plan import ObservationBuffer, mpc_action
from snakewm.policies import exact_planner_action, random_action
from snakewm.render import BODY, EMPTY, FOOD, HEAD, render_grid
from snakewm.train import checkpoint_path, load_checkpoint


def settle_food_transition(
    prev_grid: np.ndarray | None,
    board: np.ndarray,
    p_food: float,
    spawn_logits: np.ndarray | None,
    prev_body: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Keep food fixed until an eat, then grow the snake and respawn on a free cell."""
    grid = np.array(board, copy=True)
    if prev_grid is None:
        return grid
    prev_food = np.argwhere(prev_grid == FOOD)
    heads = np.argwhere(grid == HEAD)
    ate = p_food >= 0.5
    if len(prev_food) == 1 and len(heads) == 1 and tuple(heads[0]) == tuple(prev_food[0]):
        ate = True

    if prev_body and len(heads) == 1:
        new_head = (int(heads[0][0]), int(heads[0][1]))
        old_head = prev_body[0]
        if abs(new_head[0] - old_head[0]) + abs(new_head[1] - old_head[1]) == 1:
            body = [new_head] + list(prev_body)
            if not ate:
                body = body[:-1]
            grid[grid == HEAD] = EMPTY
            grid[grid == BODY] = EMPTY
            for i, (rr, cc) in enumerate(body):
                grid[rr, cc] = HEAD if i == 0 else BODY

    if not ate:
        # Food stays put until the snake actually collects it.
        if len(prev_food) == 1:
            grid[grid == FOOD] = EMPTY
            fr, fc = (int(prev_food[0][0]), int(prev_food[0][1]))
            if grid[fr, fc] == EMPTY:
                grid[fr, fc] = FOOD
        return grid

    grid[grid == FOOD] = EMPTY
    free = grid == EMPTY
    if spawn_logits is None or not free.any():
        return grid
    scores = np.array(spawn_logits, dtype=np.float64, copy=True).reshape(-1)
    scores[~free.reshape(-1)] = -1e9
    idx = int(np.argmax(scores))
    rr, cc = divmod(idx, grid.shape[1])
    if grid[rr, cc] == EMPTY:
        grid[rr, cc] = FOOD
    return grid


def frame_to_png_b64(frame: np.ndarray, scale: int = 6) -> str:
    img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def grid_to_png_b64(grid: np.ndarray, image_size: int, scale: int = 6) -> str:
    return frame_to_png_b64(render_grid(grid, image_size), scale=scale)


class InferenceSession:
    def __init__(self, cfg: Config, model_name: str = "pwe"):
        self.cfg = cfg
        self.model_name = model_name
        self.device = resolve_device(cfg.device)
        self.rng = np.random.default_rng(cfg.seed)
        self.model = None
        self.env: SnakeEnv | None = None
        self.buf = ObservationBuffer(cfg.context)
        self.seed = 20_000
        self.done = False
        self.real_score = 0
        self.pred_score = 0.0
        self.history: list[dict[str, Any]] = []
        self.load_model(model_name)

    def load_model(self, model_name: str) -> None:
        self.model_name = model_name
        path = checkpoint_path(self.cfg, model_name)
        if model_name != "copy_last" and not path.exists():
            raise FileNotFoundError(f"Missing checkpoint {path}. Train this model first.")
        self.model = load_checkpoint(self.cfg, model_name, self.device)

    def status(self) -> dict[str, Any]:
        models = {}
        for name in ("pwe", "cnn_gru", "copy_last"):
            path = checkpoint_path(self.cfg, name)
            models[name] = path.exists() or name == "copy_last"
        summary_path = resolve_path(self.cfg.output_dir) / self.cfg.name / "pipeline_summary.json"
        summary = None
        if summary_path.exists():
            import json

            summary = json.loads(summary_path.read_text())
        return {
            "config": self.cfg.name,
            "device": str(self.device),
            "model": self.model_name,
            "models": models,
            "summary": summary,
        }

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        self.env = SnakeEnv(
            grid_size=self.cfg.grid_size,
            image_size=self.cfg.image_size,
            max_steps=self.cfg.max_steps,
            n_obstacles=self.cfg.n_obstacles,
            seed=self.seed,
        )
        obs = self.env.reset(seed=self.seed)
        self.buf.reset(obs.frame)
        self.done = False
        self.real_score = obs.score
        self.pred_score = float(obs.score)
        self.history = []
        return self.snapshot(obs.frame, obs.grid)

    @torch.no_grad()
    def imagine_one(self, action: int) -> dict[str, Any]:
        frames, past = self.buf.tensors(self.device)
        grids = None
        if self.model_name == "privileged":
            raise ValueError("UI inference uses image models only")
        latent = self.model.encode(frames, past, grids=grids)
        pred = self.model.imagine_step(
            latent, torch.tensor([action], device=self.device), grids=grids
        )
        logits = pred["grid_logits"][0].detach().cpu().numpy()
        raw = logits.argmax(-1).reshape(self.cfg.grid_size, self.cfg.grid_size)
        board = legalize_grid(raw, logits)
        p_food = float(torch.sigmoid(pred["food_logit"])[0].item())
        spawn_logits = pred["spawn_logits"][0].detach().cpu().numpy()
        prev_grid = None if self.env is None else self.env.grid()
        prev_body = None if self.env is None else list(self.env.body)
        board = settle_food_transition(prev_grid, board, p_food, spawn_logits, prev_body)
        return {
            "grid": board,
            "raw_grid": raw,
            "frame": render_grid(board, self.cfg.image_size),
            "p_food": p_food,
            "p_collision": float(torch.sigmoid(pred["collision_logit"])[0].item()),
            "p_stop": float(torch.sigmoid(pred["stop_logit"])[0].item()),
            "value": float(pred["value"][0].item()),
            "logits": logits,
        }

    def choose_action(self, policy: str, action: int | None) -> tuple[int, dict[str, Any]]:
        if policy == "manual":
            if action is None or int(action) not in range(N_ACTIONS):
                raise ValueError("manual step needs action 0, 1 or 2")
            return int(action), {}
        if policy == "random":
            return random_action(self.rng), {}
        if policy == "exact":
            return exact_planner_action(self.env, self.rng), {}
        if policy == "mpc":
            chosen, info = mpc_action(self.model, self.cfg, self.buf, self.device, self.rng)
            return chosen, info
        raise ValueError(f"Unknown policy {policy}")

    def step(self, policy: str = "manual", action: int | None = None) -> dict[str, Any]:
        if self.env is None:
            self.reset()
        if self.done:
            raise RuntimeError("Episode finished. Reset to play again.")
        chosen, plan_info = self.choose_action(policy, action)
        imagined = self.imagine_one(chosen)
        real = self.env.step(chosen)
        if real.food and self.env.food is not None:
            board = np.array(imagined["grid"], copy=True)
            board[board == FOOD] = EMPTY
            fr, fc = self.env.food
            if board[fr, fc] == EMPTY:
                board[fr, fc] = FOOD
                imagined["grid"] = board
                imagined["frame"] = render_grid(board, self.cfg.image_size)
        self.buf.push(chosen, real.frame)
        self.real_score = real.score
        if not real.terminated:
            self.pred_score += imagined["p_food"]
        self.done = bool(real.terminated or real.truncated)
        metrics = board_metrics(imagined["raw_grid"], real.grid, logits=imagined["logits"])
        event = {
            "t": len(self.history) + 1,
            "action": chosen,
            "action_name": ACTION_NAMES[chosen],
            "p_food": imagined["p_food"],
            "p_collision": imagined["p_collision"],
            "real_food": int(real.food),
            "real_collision": int(real.collision),
            "real_score": real.score,
            "pred_score": self.pred_score,
            "head_err": metrics["head_err"],
            "cell_acc": metrics["cell_acc"],
            "plan": plan_info,
        }
        self.history.append(event)
        snap = self.snapshot(real.frame, real.grid, imagined)
        snap["event"] = event
        snap["terminated"] = real.terminated
        snap["truncated"] = real.truncated
        return snap

    @torch.no_grad()
    def open_loop(self, horizon: int = 8, policy: str = "random") -> dict[str, Any]:
        if self.env is None:
            self.reset()
        start = self.snapshot(self.env.frame(), self.env.grid())
        env_state = self.env.clone_state()
        buf_frames = list(self.buf.frames)
        buf_actions = list(self.buf.actions)
        frames, past = self.buf.tensors(self.device)
        latent = self.model.encode(frames, past)
        steps = []
        done = False
        for k in range(horizon):
            if policy == "exact":
                action = exact_planner_action(self.env, self.rng)
            elif policy == "manual":
                action = 1
            else:
                action = random_action(self.rng)
            pred = self.model.imagine_step(latent, torch.tensor([action], device=self.device))
            latent = pred["latent"]
            logits = pred["grid_logits"][0].detach().cpu().numpy()
            raw = logits.argmax(-1).reshape(self.cfg.grid_size, self.cfg.grid_size)
            board = legalize_grid(raw, logits)
            prev_grid = self.env.grid() if not done else None
            prev_body = list(self.env.body) if not done else None
            board = settle_food_transition(
                prev_grid,
                board,
                float(torch.sigmoid(pred["food_logit"])[0].item()),
                pred["spawn_logits"][0].detach().cpu().numpy(),
                prev_body,
            )
            imagined_frame = render_grid(board, self.cfg.image_size)
            real_frame = None
            real_grid = None
            food = collision = 0
            if not done:
                real = self.env.step(action)
                real_frame = real.frame
                real_grid = real.grid
                food = real.food
                collision = real.collision
                done = bool(real.terminated or real.truncated)
            steps.append(
                {
                    "k": k + 1,
                    "action": action,
                    "action_name": ACTION_NAMES[action],
                    "p_food": float(torch.sigmoid(pred["food_logit"])[0].item()),
                    "p_collision": float(torch.sigmoid(pred["collision_logit"])[0].item()),
                    "real_food": int(food),
                    "real_collision": int(collision),
                    "imagined_png": frame_to_png_b64(imagined_frame),
                    "real_png": None if real_frame is None else frame_to_png_b64(real_frame),
                    "metrics": None
                    if real_grid is None
                    else board_metrics(raw, real_grid, logits=logits),
                }
            )
        # Restore closed-loop state so open-loop inspection does not consume the live episode.
        self.env.restore_state(env_state)
        self.buf.frames.clear()
        self.buf.actions.clear()
        for frame in buf_frames:
            self.buf.frames.append(frame)
        for action in buf_actions:
            self.buf.actions.append(action)
        return {"start": start, "steps": steps, "horizon": horizon, "policy": policy}

    def snapshot(
        self,
        real_frame: np.ndarray,
        real_grid: np.ndarray,
        imagined: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "seed": self.seed,
            "done": self.done,
            "real_score": self.real_score,
            "pred_score": self.pred_score,
            "model": self.model_name,
            "real_png": frame_to_png_b64(real_frame),
            "real_grid": real_grid.tolist(),
            "history": self.history[-24:],
        }
        if imagined is not None:
            payload.update(
                {
                    "imagined_png": frame_to_png_b64(imagined["frame"]),
                    "imagined_grid": imagined["grid"].tolist(),
                    "p_food": imagined["p_food"],
                    "p_collision": imagined["p_collision"],
                    "p_stop": imagined["p_stop"],
                    "value": imagined["value"],
                }
            )
        return payload
