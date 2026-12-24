#!/usr/bin/env python3
"""CLI for the PWE-Action Snake world-model process."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snakewm.config import load_config, resolve_path
from snakewm.dataset import generate_all
from snakewm.device import resolve_device
from snakewm.evaluate import evaluate_model, save_open_loop_preview
from snakewm.plan import play_policy
from snakewm.routing import evaluate_routing
from snakewm.train import train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PWE-Action Snake world model")
    p.add_argument("--config", default=str(ROOT / "configs" / "mac.json"))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("test", help="Run simulator and model unit tests")
    sub.add_parser("generate", help="Generate train/val/test/stress episodes")

    t = sub.add_parser("train", help="Train one world model")
    t.add_argument("--model", default="pwe", choices=["pwe", "cnn_gru", "action_blind", "privileged", "copy_last"])
    t.add_argument("--steps", type=int, default=None)

    e = sub.add_parser("eval", help="Evaluate dynamics and events")
    e.add_argument("--model", default="pwe")
    e.add_argument("--split", default="test", choices=["train", "val", "test", "stress"])

    pl = sub.add_parser("play", help="Closed-loop play")
    pl.add_argument("--policy", default="mpc", choices=["random", "exact", "mpc"])
    pl.add_argument("--model", default="pwe")
    pl.add_argument("--episodes", type=int, default=None)

    sub.add_parser("route", help="Compare token routing methods")
    pipe = sub.add_parser("pipeline", help="Run the V1-V3 debug process end to end")
    pipe.add_argument("--steps", type=int, default=None)
    ui = sub.add_parser("ui", help="Open the local inference viewer")
    ui.add_argument("--model", default="pwe", choices=["pwe", "cnn_gru", "copy_last"])
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8765)
    return p.parse_args()


def run_tests() -> int:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def run_pipeline(cfg, steps: int | None) -> None:
    print(f"device: {resolve_device(cfg.device)}")
    generate_all(cfg)
    train_model(cfg, "copy_last")
    train_model(cfg, "cnn_gru", steps=steps)
    train_model(cfg, "pwe", steps=steps)
    copy_report = evaluate_model(cfg, "copy_last", split="test", horizons=(1, 4))
    cnn_report = evaluate_model(cfg, "cnn_gru", split="test", horizons=(1, 4))
    pwe_report = evaluate_model(cfg, "pwe", split="test", horizons=(1, 4))
    preview = save_open_loop_preview(cfg, "pwe")
    random_play = play_policy(cfg, "random")
    exact_play = play_policy(cfg, "exact")
    mpc_play = play_policy(cfg, "mpc", model_name="pwe")
    routing = evaluate_routing(cfg, budget=32)
    summary = {
        "copy_last_h1_cell_acc": copy_report["horizons"]["1"]["board"].get("cell_acc"),
        "cnn_gru_h1_cell_acc": cnn_report["horizons"]["1"]["board"].get("cell_acc"),
        "pwe_h1_cell_acc": pwe_report["horizons"]["1"]["board"].get("cell_acc"),
        "pwe_h1_food_recall": pwe_report["horizons"]["1"]["food"].get("recall"),
        "random_avg_food": random_play["avg_food"],
        "exact_avg_food": exact_play["avg_food"],
        "mpc_avg_food": mpc_play["avg_food"],
        "preview": str(preview),
        "routing": routing["methods"],
    }
    out = resolve_path(cfg.output_dir) / cfg.name / "pipeline_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("PIPELINE SUMMARY")
    print(json.dumps(summary, indent=2))


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    if args.cmd == "test":
        return run_tests()
    if args.cmd == "generate":
        generate_all(cfg)
        return 0
    if args.cmd == "train":
        train_model(cfg, args.model, steps=args.steps)
        return 0
    if args.cmd == "eval":
        evaluate_model(cfg, args.model, split=args.split, horizons=(1, 4, 8))
        save_open_loop_preview(cfg, args.model)
        return 0
    if args.cmd == "play":
        play_policy(cfg, args.policy, model_name=args.model, episodes=args.episodes)
        return 0
    if args.cmd == "route":
        evaluate_routing(cfg)
        return 0
    if args.cmd == "pipeline":
        run_pipeline(cfg, steps=args.steps)
        return 0
    if args.cmd == "ui":
        from snakewm.ui_server import serve_ui

        serve_ui(cfg, host=args.host, port=args.port, model=args.model)
        return 0
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
