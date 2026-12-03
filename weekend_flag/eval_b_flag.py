"""Evaluate refined Agent B PPO on validation scenarios with lane-state dropout.

This evaluator is validation-only. It applies the finalized paired observation
corruption to indices 1 and 2 using the same mask value and burst length as
training. Each validation scenario receives an independent deterministic
corruption RNG stream: dropout_seed_base + scenario_seed.

Reserved final-test scenarios are intentionally inaccessible here.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from agent_b_config import (
    ROOT,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
    episode,
    summarize,
)
from weekend_flag.lane_state_with_flag import LaneStateBurstWithFlag


EXPECTED_TYPE = "paired_lane_state_burst_with_flag"
EXPECTED_INDICES = [1, 2]
EXPECTED_MASK_VALUE = 0.5
EXPECTED_BURST_LENGTH = 3
EXPECTED_TRAIN_FRACTION = 0.30


def _validate_flag_spaces(env):
    if env.observation_space.shape != (276,) or env.action_space.shape != (2,):
        raise RuntimeError('Expected flag evaluator 276 inputs and 2 action dimensions')


def _require_controlled_training_metadata(metadata):
    dropout = metadata.get("lane_state_dropout")
    if not isinstance(dropout, dict):
        raise RuntimeError(
            "Run metadata has no lane_state_dropout block; refusing to treat "
            "a LiDAR-pilot or unrelated run as refined Agent B."
        )

    if dropout.get("type") != EXPECTED_TYPE:
        raise RuntimeError(
            f"Unexpected dropout type: {dropout.get('type')!r}; "
            f"expected {EXPECTED_TYPE!r}."
        )

    if list(dropout.get("masked_indices", [])) != EXPECTED_INDICES:
        raise RuntimeError(
            f"Unexpected masked indices: {dropout.get('masked_indices')!r}; "
            f"expected {EXPECTED_INDICES}."
        )

    if abs(float(dropout.get("mask_value")) - EXPECTED_MASK_VALUE) > 1e-12:
        raise RuntimeError(
            f"Unexpected training mask value: {dropout.get('mask_value')!r}; "
            f"expected {EXPECTED_MASK_VALUE}."
        )

    if int(dropout.get("burst_length_decisions")) != EXPECTED_BURST_LENGTH:
        raise RuntimeError(
            f"Unexpected training burst length: {dropout.get('burst_length_decisions')!r}; "
            f"expected {EXPECTED_BURST_LENGTH}."
        )

    if abs(float(dropout.get("target_decision_fraction")) - EXPECTED_TRAIN_FRACTION) > 1e-12:
        raise RuntimeError(
            f"Unexpected training dropout fraction: {dropout.get('target_decision_fraction')!r}; "
            f"expected {EXPECTED_TRAIN_FRACTION}."
        )

    return dropout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        required=True,
        help="Existing refined Agent B run name under results/agent_b",
    )
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint basename, without .zip",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="First N validation scenarios (max 50)",
    )
    parser.add_argument(
        "--dropout-fraction",
        type=float,
        default=0.0,
        help="Evaluation masked-decision fraction, from 0 to 1",
    )
    parser.add_argument(
        "--dropout-seed-base",
        type=int,
        default=2_000_033,
        help="Evaluation dropout RNG seed base; scenario seed is added",
    )
    args = parser.parse_args()

    if not args.checkpoint or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in args.checkpoint
    ):
        parser.error("Use a checkpoint basename, not a path.")
    if not 0.0 <= args.dropout_fraction <= 1.0:
        parser.error("--dropout-fraction must be between 0 and 1")
    if args.dropout_seed_base < 0:
        parser.error("--dropout-seed-base must be nonnegative")

    run = run_path(args.run)
    metadata_file = run / "run.json"
    if not metadata_file.is_file():
        parser.error(f"Agent B training metadata not found: {metadata_file}")

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        parser.error(
            f"Refusing to evaluate incomplete training run: {metadata.get('status')}"
        )

    if metadata.get("kind") != "refined_lane_state_controlled_flag276":
        raise RuntimeError('Not a 276-input B flag run')
    if metadata.get("missingness_flag", {}).get("index") != 275:
        raise RuntimeError('Flag feature metadata missing')
    training_dropout = _require_controlled_training_metadata(metadata)

    start_seed, count = metadata["splits"]["validation"]
    test_start, test_count = metadata["splits"]["test_reserved"]

    # Development evaluator is deliberately validation-only.
    if start_seed >= test_start or start_seed + count > test_start:
        raise RuntimeError(
            "Validation split overlaps the reserved final-test split; refusing to run."
        )
    if not 1 <= args.episodes <= count:
        parser.error(f"--episodes must be between 1 and {count}")

    checkpoint = run / "checkpoints" / f"{args.checkpoint}.zip"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    current = versions()
    for package, saved in metadata["versions"]["packages"].items():
        if current["packages"][package].split("+")[0] != saved.split("+")[0]:
            raise RuntimeError(
                f"{package} version mismatch: saved {saved}, "
                f"current {current['packages'][package]}"
            )

    from agent_b_env import AgentBMetaDriveEnv
    from stable_baselines3 import PPO

    config = environment_config(
        "validation",
        base=metadata["env_overrides"],
        splits=metadata["splits"],
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    pct = round(args.dropout_fraction * 100)
    label = (
        f"{args.checkpoint}_lane12_p{pct:03d}_"
        f"b{EXPECTED_BURST_LENGTH}_m0p5_{stamp}"
    )
    output = run / "evaluation_lane_state" / label
    output.mkdir(parents=True, exist_ok=False)

    # Preserve exact evaluation source/provenance beside the result.
    shutil.copy2(
        Path(__file__).resolve(),
        output / "evaluate_agent_b_lane_state.py",
    )
    for name in (
        "agent_b_config.py",
        "agent_b_env.py",
        "lane_state_dropout.py",
    ):
        source = ROOT / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing evaluation source file: {source}")
        shutil.copy2(source, output / name)

    record = {
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "split": "validation",
        "scenario_seeds": list(range(start_seed, start_seed + args.episodes)),
        "reserved_final_test": [test_start, test_count],
        "deterministic_policy": True,
        "device": "cpu",
        "versions": current,
        "env_config": config,
        "training_lane_state_dropout": {
            "type": training_dropout["type"],
            "masked_indices": training_dropout["masked_indices"],
            "mask_value": training_dropout["mask_value"],
            "target_decision_fraction": training_dropout["target_decision_fraction"],
            "burst_length_decisions": training_dropout["burst_length_decisions"],
        },
        "lane_state_dropout": {
            "type": EXPECTED_TYPE,
            "masked_indices": EXPECTED_INDICES,
            "mask_value": EXPECTED_MASK_VALUE,
            "target_decision_fraction": args.dropout_fraction,
            "burst_length_decisions": EXPECTED_BURST_LENGTH,
            "per_scenario_rng_seed_rule": "dropout_seed_base + scenario_seed",
            "dropout_seed_base": args.dropout_seed_base,
        },
        "status": "started",
    }
    write_json(output / "evaluation.json", record)

    base_env = AgentBMetaDriveEnv(config)
    env = LaneStateBurstWithFlag(
        base_env,
        target_fraction=args.dropout_fraction,
        burst_length=EXPECTED_BURST_LENGTH,
        rng_seed=args.dropout_seed_base,
        mask_value=EXPECTED_MASK_VALUE, trace_limit=1800,
    )

    rows = []
    try:
        _validate_flag_spaces(env)
        model = PPO.load(str(checkpoint), device="cpu")
        predict = lambda obs: model.predict(obs, deterministic=True)[0]

        with (output / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = None

            for seed in range(start_seed, start_seed + args.episodes):
                # Independent per-scenario corruption stream. This is the same
                # rule used for the frozen-Agent-A lane-state pilot.
                this_rng_seed = args.dropout_seed_base + seed
                env.rng = np.random.default_rng(this_rng_seed)
                env.rng_seed = this_rng_seed

                before = env.statistics()
                row = episode(env, predict, seed, config["horizon"])
                after = env.statistics()

                policy_decisions = (
                    after["actual_policy_decisions"]
                    - before["actual_policy_decisions"]
                )
                masked_decisions = (
                    after["actual_masked_decisions"]
                    - before["actual_masked_decisions"]
                )

                row.update(
                    {
                        "dropout_rng_seed": this_rng_seed,
                        "policy_decisions": policy_decisions,
                        "masked_decisions": masked_decisions,
                        "masked_fraction": (
                            masked_decisions / policy_decisions
                            if policy_decisions
                            else 0.0
                        ),
                    }
                )

                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()

                writer.writerow(row)
                handle.flush()
                rows.append(row)

                print(
                    f"Seed {seed}: success={row['success']} "
                    f"collision={row['any_collision']} "
                    f"offroad={row['out_of_road']} "
                    f"route={row['route_completion']:.1%} "
                    f"reward={row['episode_reward']:.2f} "
                    f"dropout={row['masked_fraction']:.1%} "
                    f"({masked_decisions}/{policy_decisions})",
                    flush=True,
                )
    finally:
        env.close()

    summary = summarize(rows)
    total_masked = sum(row["masked_decisions"] for row in rows)
    total_decisions = sum(row["policy_decisions"] for row in rows)
    summary["lane_state_dropout"] = {
        "type": EXPECTED_TYPE,
        "masked_indices": EXPECTED_INDICES,
        "mask_value": EXPECTED_MASK_VALUE,
        "target_decision_fraction": args.dropout_fraction,
        "actual_masked_decisions": total_masked,
        "actual_policy_decisions": total_decisions,
        "actual_masked_fraction": (
            total_masked / total_decisions if total_decisions else 0.0
        ),
        "burst_length_decisions": EXPECTED_BURST_LENGTH,
        "dropout_seed_base": args.dropout_seed_base,
    }

    summary["missingness_flag_diagnostics"] = env.diagnostics()
    env.export_trace(output / "true_vs_inserted_sample.csv")
    shutil.copy2(Path(__file__).resolve().parent / "lane_state_with_flag.py", output / "lane_state_with_flag.py")
    write_json(output / "summary.json", summary)
    record["status"] = "complete"
    record["lane_state_dropout"].update(summary["lane_state_dropout"])
    write_json(output / "evaluation.json", record)

    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(f"Validation saved: {output}", flush=True)


if __name__ == "__main__":
    main()
