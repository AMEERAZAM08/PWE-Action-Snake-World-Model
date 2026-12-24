"""Forward-pass checks for the world models."""

from __future__ import annotations

import unittest

import torch

from snakewm.config import Config
from snakewm.models import build_model


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(batch_size=2, n_slots=8, n_dynamics_blocks=2, embed_dim=64, n_heads=4)
        self.frames = torch.rand(2, 4, 3, 80, 80)
        self.past = torch.randint(0, 3, (2, 4))
        self.actions = torch.randint(0, 3, (2,))
        self.grids = torch.randint(0, 5, (2, 4, 10, 10))

    def test_pwe_shapes(self):
        model = build_model("pwe", self.cfg)
        latent = model.encode(self.frames, self.past)
        self.assertEqual(tuple(latent.shape), (2, 100, 64))
        pred = model.imagine_step(latent, self.actions)
        self.assertEqual(tuple(pred["grid_logits"].shape), (2, 100, 5))
        self.assertEqual(tuple(pred["food_logit"].shape), (2,))
        current = model.decode_grid(latent)
        self.assertEqual(tuple(current.shape), (2, 100, 5))

    def test_cnn_gru_and_baselines(self):
        for name in ("cnn_gru", "action_blind", "copy_last", "privileged"):
            model = build_model(name, self.cfg)
            latent = model.encode(self.frames, self.past, grids=self.grids)
            pred = model.imagine_step(latent, self.actions, grids=self.grids)
            self.assertEqual(pred["grid_logits"].shape[-1], 5)


if __name__ == "__main__":
    unittest.main()
