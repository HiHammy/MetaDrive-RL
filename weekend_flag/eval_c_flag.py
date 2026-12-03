r"""Validation-only evaluator for frozen Agent C RecurrentPPO checkpoints.

Run from the MetaDriveRL project root using package mode:
  .\.venv\Scripts\python.exe -m agent_c.evaluate_agent_c \
      --run c_benchmark_20480_s0 --episodes 2 --dropout-fraction 0.30

IMPORTANT: Uses the identical 30% paired lane-state dropout evaluation
schedule as the refined Agent B evaluator. Never accesses the reserved
final-test scenario split. Each episode starts with fresh LSTM memory.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import traceback

import numpy as np
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from weekend_flag.lane_state_with_flag import LaneStateBurstWithFlag
from agent_c.agent_c_config import (
    PROJECT_ROOT, RESULTS, ENV_CONFIG, SPLITS, REFERENCE_ACTUAL_STEPS,
)

EVENTS = (
    "crash_vehicle", "crash_object", "crash_building", "crash_human",
    "crash_sidewalk", "out_of_road",
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def verify_training_and_sources(metadata):
    if metadata.get("status") != "complete":
        raise ValueError("Refusing to evaluate an incomplete Agent C training run")
    if metadata.get("kind") != "agent_c_recurrent_ppo_lane12_flag276":
        raise ValueError("Not a controlled Agent C recurrent PPO run")
    if metadata.get("missingness_flag", {}).get("index") != 275:
        raise ValueError('Flag feature metadata missing')
    if (metadata.get("algorithm"), metadata.get("policy")) != ("RecurrentPPO", "MlpLstmPolicy"):
        raise ValueError("Unexpected Agent C algorithm or policy")
    if metadata["env_overrides"] != ENV_CONFIG or metadata["splits"] != SPLITS:
        raise ValueError("Agent C environment/splits differ from frozen B reference")
    if metadata.get("agent_B_reference_actual_steps") != REFERENCE_ACTUAL_STEPS:
        raise ValueError("Agent B step budget reference changed")
    drop = metadata.get("lane_state_dropout", {})
    if (drop.get("indices") != [1, 2] or drop.get("mask_value") != 0.5
            or drop.get("target_fraction") != 0.30 or drop.get("burst_length") != 3):
        raise ValueError("Unexpected Agent C training dropout configuration")

    for name, expected_hash in metadata.get("frozen_source_hashes", {}).items():
        path = PROJECT_ROOT / "agent_b" / name
        if not path.is_file() or sha256(path) != expected_hash:
            raise ValueError(f"Shared Agent B source drift detected: {name}")
    if set(metadata.get("frozen_source_hashes", {})) != {"agent_b_env.py", "lane_state_dropout.py"}:
        raise ValueError("Missing shared-source provenance")

    for package in ("stable-baselines3", "sb3-contrib", "metadrive-simulator", "gymnasium"):
        expected = metadata["versions"][package]
        current = importlib.metadata.version(package)
        if expected != current:
            raise ValueError(f"Version drift for {package}: trained {expected}, now {current}")


def collect_episode(env, model, scenario_seed, horizon):
    """Evaluate with *fresh* recurrent hidden/cell states on every episode."""
    observation, _ = env.reset(seed=scenario_seed)
    lstm_state = None
    episode_start = np.array([True], dtype=bool)
    total_reward = 0.0
    flags = {name: False for name in EVENTS}

    for step in range(1, horizon + 1):
        action, lstm_state = model.predict(
            observation, state=lstm_state, episode_start=episode_start,
            deterministic=True,
        )
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise RuntimeError(f"Invalid Agent C action in scenario {scenario_seed}: {action}")
        observation, reward, terminated, truncated, info = env.step(action)
        episode_start[0] = False
        total_reward += float(reward)
        for event in EVENTS:
            flags[event] |= bool(info.get(event, False))
        if terminated or truncated:
            if "route_completion" not in info:
                raise KeyError("Missing route_completion on completed episode")
            return {
                "scenario_seed": scenario_seed,
                "success": bool(info.get("arrive_dest", False)),
                **flags,
                "any_collision": any(flags[e] for e in EVENTS if e.startswith("crash_")),
                "route_completion": float(info["route_completion"]),
                "episode_reward": total_reward,
                "episode_length": step,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "max_step": bool(info.get("max_step", False)),
            }
    raise RuntimeError("Episode did not end within the frozen configured horizon")


def summarize(rows):
    if not rows:
        raise ValueError("No completed validation episodes")
    mean = lambda key: sum(float(row[key]) for row in rows) / len(rows)
    return {
        "episodes": len(rows),
        "success_rate": mean("success"),
        "vehicle_collision_rate": mean("crash_vehicle"),
        "any_collision_rate": mean("any_collision"),
        "off_road_rate": mean("out_of_road"),
        "mean_route_completion": mean("route_completion"),
        "mean_episode_reward": mean("episode_reward"),
        "mean_episode_length": mean("episode_length"),
        "truncation_rate": mean("truncated"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Existing completed run under results/agent_c")
    parser.add_argument("--checkpoint", default="final", help="Checkpoint basename, without .zip")
    parser.add_argument("--episodes", type=int, default=2, help="First N validation scenarios (maximum 50)")
    parser.add_argument("--dropout-fraction", type=float, default=0.30)
    parser.add_argument("--dropout-seed-base", type=int, default=2_000_033)
    args = parser.parse_args()

    for value, name in ((args.run, "run"), (args.checkpoint, "checkpoint")):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", value):
            parser.error(f"--{name} must be a simple existing name")
    if not 0.0 <= args.dropout_fraction <= 1.0:
        parser.error("--dropout-fraction must be between 0 and 1")
    if args.dropout_seed_base < 0:
        parser.error("--dropout-seed-base must be nonnegative")

    run_dir = RESULTS / args.run
    metadata_file = run_dir / "run.json"
    checkpoint = run_dir / "checkpoints" / f"{args.checkpoint}.zip"
    if not metadata_file.is_file() or not checkpoint.is_file():
        parser.error("Run metadata or specified checkpoint does not exist")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    verify_training_and_sources(metadata)

    val_start, val_count = SPLITS["validation"]
    reserved_start, reserved_count = SPLITS["test_reserved"]
    if val_start + val_count > reserved_start:
        raise ValueError("Validation overlaps reserved test scenarios")
    if not 1 <= args.episodes <= val_count:
        parser.error(f"--episodes must be 1 through {val_count}")
    validation_seeds = list(range(val_start, val_start + args.episodes))
    if any(reserved_start <= s < reserved_start + reserved_count for s in validation_seeds):
        raise ValueError("Evaluation attempts to touch reserved test scenarios")

    config = json.loads(json.dumps(metadata["env_overrides"]))
    config.update(start_seed=val_start, num_scenarios=val_count)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    pct = int(round(args.dropout_fraction * 100))
    output_dir = run_dir / "evaluation_lane_state" / (
        f"{args.checkpoint}_lane12_p{pct:03d}_b3_m0p5_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    for src in (
        Path(__file__).resolve(),
        PROJECT_ROOT / "agent_c" / "agent_c_config.py",
        PROJECT_ROOT / "agent_b" / "agent_b_env.py",
        PROJECT_ROOT / "agent_b" / "lane_state_dropout.py",
    ):
        shutil.copy2(src, output_dir / src.name)

    record = {
        "status": "started",
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "training_seed": metadata["training_seed"],
        "training_steps": metadata["actual_steps"],
        "training_is_benchmark": "benchmark" in args.run.lower(),
        "algorithm": "RecurrentPPO",
        "lstm_handling": "state=None and episode_start=True at every new scenario; state maintained within scenario",
        "deterministic_policy": True,
        "split": "validation",
        "scenario_seeds": validation_seeds,
        "reserved_final_test": [reserved_start, reserved_count],
        "env_config": config,
        "lane_state_dropout": {
            "indices": [1, 2], "mask_value": 0.5,
            "target_decision_fraction": args.dropout_fraction,
            "burst_length_decisions": 3,
            "per_scenario_rng_seed_rule": "dropout_seed_base + scenario_seed",
            "dropout_seed_base": args.dropout_seed_base,
        },
        "sources": {"training_run_json_sha256": sha256(metadata_file)},
    }
    write_json(output_dir / "evaluation.json", record)

    env = None
    rows = []
    try:
        base = AgentBMetaDriveEnv(config)
        env = LaneStateBurstWithFlag(
            base,
            target_fraction=args.dropout_fraction,
            burst_length=3, rng_seed=args.dropout_seed_base,
            mask_value=0.5, trace_limit=1800,
        )
        if env.observation_space.shape != (276,) or env.action_space.shape != (2,):
            raise ValueError("Unexpected environment observation/action dimensions")
        model = RecurrentPPO.load(str(checkpoint), device="cpu")
        if model.policy.observation_space.shape != (276,) or model.policy.action_space.shape != (2,):
            raise ValueError("Checkpoint observation/action shapes do not match environment")

        with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = None
            for scenario_seed in validation_seeds:
                dropout_seed = args.dropout_seed_base + scenario_seed
                env.rng = np.random.default_rng(dropout_seed)
                env.rng_seed = dropout_seed
                before = env.statistics()
                row = collect_episode(env, model, scenario_seed, config["horizon"])
                after = env.statistics()
                decisions = after["actual_policy_decisions"] - before["actual_policy_decisions"]
                masked = after["actual_masked_decisions"] - before["actual_masked_decisions"]
                if decisions != row["episode_length"]:
                    raise RuntimeError(f"Unexpected policy-decision count in scenario {scenario_seed}")
                row.update({
                    "dropout_rng_seed": dropout_seed,
                    "policy_decisions": decisions,
                    "masked_decisions": masked,
                    "masked_fraction": masked / decisions,
                    "mask_value": 0.5,
                })
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                rows.append(row)
                print(
                    f"Seed {scenario_seed}: success={row['success']} "
                    f"collision={row['any_collision']} offroad={row['out_of_road']} "
                    f"route={row['route_completion']:.1%} "
                    f"reward={row['episode_reward']:.2f} "
                    f"dropout={row['masked_fraction']:.1%} "
                    f"({masked}/{decisions})",
                    flush=True,
                )
        summary = summarize(rows)
        summary["lane_state_dropout"] = {
            **record["lane_state_dropout"],
            "actual_policy_decisions": sum(r["policy_decisions"] for r in rows),
            "actual_masked_decisions": sum(r["masked_decisions"] for r in rows),
        }
        n = summary["lane_state_dropout"]["actual_policy_decisions"]
        summary["lane_state_dropout"]["actual_masked_fraction"] = (
            summary["lane_state_dropout"]["actual_masked_decisions"] / n if n else 0.0
        )
        summary["missingness_flag_diagnostics"] = env.diagnostics()
        env.export_trace(output_dir / "true_vs_inserted_sample.csv")
        shutil.copy2(Path(__file__).resolve().parent / "lane_state_with_flag.py", output_dir / "lane_state_with_flag.py")
        write_json(output_dir / "summary.json", summary)
        record["status"] = "complete"
        record["summary"] = summary
        write_json(output_dir / "evaluation.json", record)
        print("\n=== AGENT C VALIDATION SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Validation saved: {output_dir}", flush=True)
    except BaseException:
        record["status"] = "interrupted_or_failed"
        record["error"] = traceback.format_exc()
        record["episodes_completed"] = len(rows)
        write_json(output_dir / "evaluation.json", record)
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
