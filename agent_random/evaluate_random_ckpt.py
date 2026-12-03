"""Checkpoint diagnostic evaluator for randomized-trained B/C models.

Fixed reproducible scenarios 1000..1049. No reserved test use. Modes:
 random_outage: same U[0,1) replacement per 3-step outage as training
 fixed05: historical fixed-value masking (evaluation shift)
 clean: no outages (unperturbed observation)
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import SPLITS, environment_config, PROJECT_ROOT
from agent_random.random_dropout import UniformOutageDropout

EVAL_DROPOUT_SEED = 2_000_033
EVAL_REPLACEMENT_SEED = 6_700_033
EVENTS = ("out_of_road", "crash_vehicle", "crash_object", "crash_building",
          "crash_human", "crash_sidewalk")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="name inside results/agent_random")
    p.add_argument("--mode", choices=["random_outage", "fixed05", "clean"],
                   default="random_outage")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--checkpoint", required=True, help="final or agent_c_<steps>_steps / agent_b_<steps>_steps")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", args.run):
        p.error("Invalid run name")
    if not 1 <= args.episodes <= 50:
        p.error("--episodes must be 1..50")
    if SPLITS["validation"] != [1000, 50] or SPLITS["test_reserved"] != [2000, 100]:
        raise RuntimeError("Splits drifted; reserved test protected")
    base = PROJECT_ROOT / "results" / "agent_random" / args.run
    metadata = json.loads((base / "run.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise RuntimeError("Training is not complete")
    agent = metadata["agent"]
    if args.checkpoint == "final":
        expected_steps = metadata["actual_steps"]
    else:
        prefix = "agent_b" if agent == "B" else "agent_c"
        match = re.fullmatch(rf"{prefix}_(\d+)_steps", args.checkpoint)
        if not match:
            p.error("Checkpoint name does not match model algorithm")
        expected_steps = int(match.group(1))
        if (expected_steps <= 0 or expected_steps >= metadata["actual_steps"]
                or expected_steps % 20480 != 0):
            p.error("Intermediate checkpoint steps invalid")
    checkpoint = base / "checkpoints" / (args.checkpoint + ".zip")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")
    cls = PPO if agent == "B" else RecurrentPPO
    model = cls.load(str(checkpoint), device="cpu")
    if model.num_timesteps != expected_steps:
        raise RuntimeError("Checkpoint does not match training metadata")
    if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
        raise RuntimeError("Unexpected saved policy spaces")

    env0 = AgentBMetaDriveEnv(environment_config("validation"))
    if args.mode == "random_outage":
        env = UniformOutageDropout(env0, target_fraction=.3, burst_length=3,
                                   rng_seed=EVAL_DROPOUT_SEED,
                                   replacement_rng_seed=EVAL_REPLACEMENT_SEED)
    else:
        env = LaneStateBurstDropout(env0,
              target_fraction=0. if args.mode == "clean" else .3,
              burst_length=3, rng_seed=EVAL_DROPOUT_SEED, mask_value=.5)
    print(f"EVALUATING {agent} | checkpoint={args.checkpoint} | saved_steps={model.num_timesteps} | mode={args.mode}", flush=True)
    rows = []
    try:
        for scenario in range(1000, 1000 + args.episodes):
            env.rng_seed = EVAL_DROPOUT_SEED + scenario
            env.rng = np.random.default_rng(env.rng_seed)
            if args.mode == "random_outage":
                env.replacement_rng_seed = EVAL_REPLACEMENT_SEED + scenario
                env.replacement_rng = np.random.default_rng(env.replacement_rng_seed)
                env.current_pair = None
                env.last_drawn_burst_id = -1
            prev_masked = env.masked_decisions
            obs, _ = env.reset(seed=scenario)
            masked = int(env.masked_decisions != prev_masked)
            masked_steps = 0
            episode_start = np.array([True], dtype=bool)
            lstm_state = None
            total_reward = 0.
            flags = {name: False for name in EVENTS}
            horizon = int(env0.config["horizon"])
            for step in range(1, horizon + 1):
                if agent == "C":
                    action, lstm_state = model.predict(obs, state=lstm_state,
                                 episode_start=episode_start, deterministic=True)
                    episode_start[0] = False
                else:
                    action, _ = model.predict(obs, deterministic=True)
                masked_steps += masked
                before = env.masked_decisions
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                for name in EVENTS:
                    flags[name] |= bool(info.get(name, False))
                if terminated or truncated:
                    break
                masked = int(env.masked_decisions != before)
            else:
                raise RuntimeError(f"Unexpected no terminal/truncation at scenario {scenario}")
            rows.append({"scenario": scenario,
                         "success": int(bool(info.get("arrive_dest", False))),
                         "route_completion": float(info["route_completion"]),
                         "offroad": int(flags["out_of_road"]),
                         "any_collision": int(any(flags[k] for k in EVENTS if k.startswith("crash_"))),
                         "steps": step, "reward": total_reward,
                         "masked_fraction": masked_steps / step})
            print(f"{agent} {args.run} {args.mode} seed={scenario} "
                  f"success={bool(rows[-1]['success'])} route={rows[-1]['route_completion']:.1%}",
                  flush=True)
    finally:
        env.close()
    out = base / "evaluation_random_ckpt" / (args.checkpoint + "_" + args.mode + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        wr = csv.DictWriter(file, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    def mean(key):
        return sum(row[key] for row in rows) / len(rows)
    summary = {"run": args.run, "agent": agent, "mode": args.mode, "checkpoint_name": args.checkpoint,
               "episodes": len(rows), "scenario_start": 1000,
               "success_rate": mean("success"),
               "mean_route_completion": mean("route_completion"),
               "offroad_rate": mean("offroad"),
               "any_collision_rate": mean("any_collision"),
               "mean_episode_reward": mean("reward"),
               "mean_mask_fraction_unweighted": mean("masked_fraction"),
               "checkpoint": str(checkpoint)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("RANDOM TRAINING VALIDATION SUMMARY\n" + json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {out}", flush=True)

if __name__ == "__main__":
    main()
