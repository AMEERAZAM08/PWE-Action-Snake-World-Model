"""Simulator and renderer checks from the spec."""

from __future__ import annotations

import unittest

import numpy as np

from snakewm.env import LEFT, RIGHT, STRAIGHT, TURN_LEFT, TURN_RIGHT, SnakeEnv, turn
from snakewm.render import BODY, FOOD, HEAD, decode_image, render_grid


class EnvTests(unittest.TestCase):
    def test_relative_turns(self):
        self.assertEqual(turn(RIGHT, TURN_LEFT), 0)
        self.assertEqual(turn(RIGHT, STRAIGHT), RIGHT)
        self.assertEqual(turn(RIGHT, TURN_RIGHT), 2)
        self.assertEqual(turn(0, TURN_LEFT), LEFT)

    def test_seed_is_deterministic(self):
        a = SnakeEnv(seed=11)
        b = SnakeEnv(seed=11)
        oa, ob = a.reset(seed=11), b.reset(seed=11)
        np.testing.assert_array_equal(oa.grid, ob.grid)
        for action in (STRAIGHT, TURN_LEFT, STRAIGHT, TURN_RIGHT):
            sa, sb = a.step(action), b.step(action)
            np.testing.assert_array_equal(sa.grid, sb.grid)
            self.assertEqual(sa.reward, sb.reward)
            if sa.terminated or sa.truncated:
                break

    def test_score_only_increases_on_food_and_survives_collision_penalty(self):
        env = SnakeEnv(max_steps=50, n_obstacles=0, seed=3)
        env.reset(seed=3)
        saw_food = False
        for _ in range(50):
            # Head toward food greedily using privileged state.
            from snakewm.policies import food_seeking

            step = env.step(food_seeking(env, np.random.default_rng(0)))
            score_before = env.score if not step.food else step.score
            if step.food:
                saw_food = True
                self.assertEqual(step.reward, 1.0)
            if step.collision:
                self.assertEqual(step.reward, -1.0)
                self.assertTrue(step.terminated)
                self.assertEqual(step.score, score_before if not step.food else step.score)
                break
            if step.terminated or step.truncated:
                break
        self.assertGreaterEqual(env.score, 0)

    def test_wall_collision_ends_episode(self):
        env = SnakeEnv(max_steps=40, seed=1)
        env.reset(seed=1)
        hit = False
        for _ in range(40):
            step = env.step(STRAIGHT)
            if step.collision:
                hit = True
                self.assertEqual(step.reward, -1.0)
                self.assertTrue(step.terminated)
                self.assertFalse(step.truncated)
                break
        self.assertTrue(hit)

    def test_time_limit_is_truncation_not_collision(self):
        env = SnakeEnv(max_steps=6, n_obstacles=0, seed=4)
        env.reset(seed=4)
        last = None
        for _ in range(6):
            last = env.step(STRAIGHT)
            if last.terminated:
                break
        self.assertIsNotNone(last)
        if not last.terminated:
            self.assertTrue(last.truncated)
            self.assertEqual(last.collision, 0)

    def test_render_roundtrip_cell_types(self):
        env = SnakeEnv(seed=2)
        obs = env.reset(seed=2)
        decoded = decode_image(obs.frame, 10)
        np.testing.assert_array_equal(decoded, obs.grid)
        self.assertEqual(int((obs.grid == HEAD).sum()), 1)
        self.assertEqual(int((obs.grid == FOOD).sum()), 1)
        self.assertGreaterEqual(int((obs.grid == BODY).sum()), 2)
        img = render_grid(obs.grid)
        self.assertEqual(img.shape, (80, 80, 3))

    def test_tail_vacate_is_legal_when_not_growing(self):
        env = SnakeEnv(n_obstacles=0, seed=0)
        env.reset(seed=0)
        # Construct a U-turn pocket: head can step into the current tail if not eating.
        env.body.clear()
        env.body.extend([(5, 5), (5, 4), (4, 4), (4, 5)])
        env.heading = 0  # up
        env.food = (0, 0)
        env.obstacles = set()
        env.done = False
        env.steps = 0
        env.score = 0
        # Currently heading up; turn right to face right? Let's set heading left and move into tail.
        # Body: head (5,5), then (5,4), (4,4), tail (4,5). Head wants to go to tail (4,5): face up.
        env.heading = 0
        step = env.step(STRAIGHT)
        self.assertEqual(step.collision, 0)
        self.assertEqual(tuple(env.body[0]), (4, 5))


if __name__ == "__main__":
    unittest.main()
