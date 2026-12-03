"""Post-hoc Agent B fallback-emergence diagnostic.

Evaluates historical Agent B checkpoints under:
1) clean observations
2) 100% raw LiDAR dropout: obs[35:275] = 0.0
3) 100% raw LiDAR dropout + indices 1 and 2 replaced by 0.5

No training occurs. Models are only loaded and evaluated.
"""

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from agent_b.agent_b_config import environment_config, episode
from agent_b.agent_b_env import AgentBMetaDriveEnv

RX = re.compile(r"agent_b_(\d+)_steps\.zip$")


def parse_targets(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def find_checkpoints(run_dir):
    out = []
    for p in (run_dir / "checkpoints").glob("agent_b_*_steps.zip"):
        m = RX.match(p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def choose_nearest(found, targets):
    chosen = {}
    for target in targets:
        steps, p = min(found, key=lambda x: abs(x[0] - target))
        chosen[steps] = p
    return sorted(chosen.items())


def make_predict(model, condition, lane_mask_value):
    def predict(obs):
        x = np.asarray(obs, dtype=np.float32).copy()

        if condition in ("lidar100", "lidar100_plus12"):
            if x.size < 275:
                raise RuntimeError(f"Expected at least 275 obs values, got {x.size}")
            x[35:275] = 0.0

        if condition == "lidar100_plus12":
            x[1] = lane_mask_value
            x[2] = lane_mask_value

        return model.predict(x, deterministic=True)[0]

    return predict


def aggregate(rows):
    n = len(rows)
    return {
        "episodes": n,
        "success_rate": sum(bool(r["success"]) for r in rows) / n,
        "collision_rate": sum(bool(r["any_collision"]) for r in rows) / n,
        "offroad_rate": sum(bool(r["out_of_road"]) for r in rows) / n,
        "mean_route_completion": sum(float(r["route_completion"]) for r in rows) / n,
        "mean_reward": sum(float(r["episode_reward"]) for r in rows) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument(
        "--targets",
        default="100000,250000,500000,750000,1000000,1250000,1500000,1750000,2000000",
    )
    ap.add_argument("--lane-mask-value", type=float, default=0.5)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    meta_file = run_dir / "run.json"
    if not meta_file.is_file():
        raise FileNotFoundError(meta_file)

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("status") != "complete":
        raise RuntimeError(f"Run status is {meta.get('status')!r}, not complete")

    start_seed, count = meta["splits"]["validation"]
    if not 1 <= args.episodes <= count:
        raise ValueError(f"--episodes must be between 1 and {count}")

    found = find_checkpoints(run_dir)
    if not found:
        raise RuntimeError("No intermediate checkpoints found")

    selected = choose_nearest(found, parse_targets(args.targets))

    print("\nSelected checkpoints:")
    for steps, p in selected:
        print(f"  {steps:>8}  {p.name}")

    config = environment_config(
        "validation",
        base=meta["env_overrides"],
        splits=meta["splits"],
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path("parallel_logs") / f"fallback_emergence_{run_dir.name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    conditions = ("clean", "lidar100", "lidar100_plus12")
    summary_rows = []

    for steps, checkpoint in selected:
        print(f"\n===== {steps} steps =====")
        model = PPO.load(str(checkpoint), device="cpu")

        for condition in conditions:
            env = AgentBMetaDriveEnv(config)
            rows = []
            try:
                predict = make_predict(model, condition, args.lane_mask_value)
                for seed in range(start_seed, start_seed + args.episodes):
                    rows.append(episode(env, predict, seed, config["horizon"]))
            finally:
                env.close()

            stats = aggregate(rows)
            summary_rows.append({
                "training_steps": steps,
                "checkpoint": checkpoint.name,
                "condition": condition,
                "lane_mask_value": (
                    args.lane_mask_value if condition == "lidar100_plus12" else ""
                ),
                **stats,
            })

            print(
                f"{condition:18s} "
                f"success={stats['success_rate']:.1%}  "
                f"offroad={stats['offroad_rate']:.1%}  "
                f"collision={stats['collision_rate']:.1%}  "
                f"route={stats['mean_route_completion']:.1%}"
            )

    csv_path = out_dir / "fallback_emergence_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    manifest = {
        "run_dir": str(run_dir),
        "episodes_per_condition": args.episodes,
        "selected_steps": [s for s, _ in selected],
        "conditions": {
            "clean": "no masking",
            "lidar100": "obs[35:275] = 0.0",
            "lidar100_plus12": (
                f"obs[35:275] = 0.0; obs[1] = obs[2] = {args.lane_mask_value}"
            ),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
