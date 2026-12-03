r"""Compare deterministic and stochastic inference for frozen Agent C models.

Run from C:\Projects\MetaDriveRL with the project's virtual environment:
  .\.venv\Scripts\python.exe -m agent_c.diagnose_agent_c_sampling

No training. Runs the same 50 training scenarios for both modes and both
training seeds under the same seeded 30% paired lane-state dropout protocol.
Results are saved under results/agent_c/diagnostics/.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import RESULTS, SPLITS, environment_config


def evaluate_scenario(env, model, scenario_seed, horizon, deterministic, model_seed):
    """Match Agent C's existing evaluation loop; vary only action sampling."""
    dropout_seed = 2_000_033 + scenario_seed
    env.rng = np.random.default_rng(dropout_seed)
    env.rng_seed = dropout_seed
    before = env.statistics()

    # Separate repeatable Torch RNG from simulator and dropout RNGs.
    torch.manual_seed(30_000_000 + model_seed * 100_000 + scenario_seed)
    obs, _ = env.reset(seed=scenario_seed)
    lstm_state = None
    episode_start = np.array([True], dtype=bool)
    total_reward = 0.0
    collision = False
    offroad = False

    for step in range(1, horizon + 1):
        action, lstm_state = model.predict(
            obs, state=lstm_state,
            episode_start=episode_start,
            deterministic=deterministic,
        )
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError(f"Invalid action in scenario {scenario_seed}: {action}")
        obs, reward, terminated, truncated, info = env.step(action)
        episode_start[0] = False
        total_reward += float(reward)
        collision |= any(bool(info.get(k, False)) for k in (
            "crash_vehicle", "crash_object", "crash_building",
            "crash_human", "crash_sidewalk",
        ))
        offroad |= bool(info.get("out_of_road", False))
        if terminated or truncated:
            after = env.statistics()
            decisions = after["actual_policy_decisions"] - before["actual_policy_decisions"]
            masked = after["actual_masked_decisions"] - before["actual_masked_decisions"]
            if decisions != step:
                raise RuntimeError(f"Decision count mismatch in scenario {scenario_seed}")
            return {
                "scenario_seed": scenario_seed,
                "success": int(bool(info.get("arrive_dest", False))),
                "route_completion": float(info["route_completion"]),
                "any_collision": int(collision),
                "offroad": int(offroad),
                "episode_reward": total_reward,
                "episode_length": step,
                "masked_decisions": masked,
                "policy_decisions": decisions,
            }
    raise RuntimeError(f"Scenario {scenario_seed} exceeded horizon {horizon}")


def summary(rows):
    return {
        "episodes": len(rows),
        "success": sum(r["success"] for r in rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "mean_route_completion": sum(r["route_completion"] for r in rows) / len(rows),
        "offroad_rate": sum(r["offroad"] for r in rows) / len(rows),
        "any_collision_rate": sum(r["any_collision"] for r in rows) / len(rows),
        "mean_episode_reward": sum(r["episode_reward"] for r in rows) / len(rows),
        "mean_episode_length": sum(r["episode_length"] for r in rows) / len(rows),
        "actual_dropout_fraction": (
            sum(r["masked_decisions"] for r in rows)
            / sum(r["policy_decisions"] for r in rows)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 50:
        parser.error("--episodes must be between 1 and 50")

    split = "train"
    start, _ = SPLITS[split]
    config = environment_config(split)
    config_horizon = config["horizon"]
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = RESULTS / "diagnostics" / f"sampling_train_p030_{now}"
    output_dir.mkdir(parents=True, exist_ok=False)
    all_rows = []
    summaries = {}

    for model_seed in (0, 1):
        run = RESULTS / f"c_lane12_lstm64_burst3_p30_2m_s{model_seed}"
        checkpoint = run / "checkpoints" / "final.zip"
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("actual_steps") != 2_007_040:
            raise RuntimeError(f"Seed {model_seed} training run not complete")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = RecurrentPPO.load(str(checkpoint), device="cpu")

        for deterministic in (True, False):
            mode = "deterministic" if deterministic else "stochastic"
            print(f"\nSEED {model_seed} | {mode} | {args.episodes} TRAIN scenarios", flush=True)
            env = LaneStateBurstDropout(
                AgentBMetaDriveEnv(environment_config(split)),
                target_fraction=0.30, burst_length=3,
                rng_seed=2_000_033, mask_value=0.5,
            )
            rows = []
            try:
                for idx, scenario in enumerate(range(start, start + args.episodes), 1):
                    result = evaluate_scenario(
                        env, model, scenario, config_horizon,
                        deterministic=deterministic, model_seed=model_seed,
                    )
                    result.update(training_seed=model_seed, mode=mode)
                    rows.append(result)
                    all_rows.append(result)
                    if idx % 10 == 0 or idx == args.episodes:
                        successes = sum(r["success"] for r in rows)
                        print(f"  {idx}/{args.episodes} episodes | success {successes}/{idx}", flush=True)
            finally:
                env.close()

            stats = summary(rows)
            summaries[f"seed{model_seed}_{mode}"] = stats
            print(
                f"  FINAL: success={stats['success_rate']:.1%} ({stats['success']}/{stats['episodes']}) "
                f"route={stats['mean_route_completion']:.1%} "
                f"offroad={stats['offroad_rate']:.1%} "
                f"collision={stats['any_collision_rate']:.1%} "
                f"dropout={stats['actual_dropout_fraction']:.1%}",
                flush=True,
            )

    with (output_dir / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (output_dir / "summary.json").write_text(
        json.dumps({"purpose": "Frozen Agent C final checkpoint action-sampling diagnostic",
                    "split": split, "scenarios": list(range(start, start + args.episodes)),
                    "target_lane_dropout_fraction": 0.30,
                    "torch_seed_rule": "30000000 + model_seed*100000 + scenario_seed",
                    "summaries": summaries}, indent=2) + "\n", encoding="utf-8"
    )

    print("\n===== PAIRED COMPARISON =====", flush=True)
    for model_seed in (0, 1):
        det = summaries[f"seed{model_seed}_deterministic"]
        stoch = summaries[f"seed{model_seed}_stochastic"]
        print(
            f"Seed {model_seed}: deterministic={det['success_rate']:.1%} "
            f"vs stochastic={stoch['success_rate']:.1%}; "
            f"difference={100 * (stoch['success_rate'] - det['success_rate']):+.1f} pp",
            flush=True,
        )
    print(f"Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
