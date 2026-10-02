"""Stage-1 audit of the existing Agent B LiDAR-dropout evaluation pipeline.

This script does NOT train, modify checkpoints, or touch reserved final-test scenarios.

It verifies, using the project's existing LidarBurstDropout wrapper, that:
  * the policy observation has exactly 275 values;
  * at 0% dropout, the policy receives the raw observation unchanged;
  * at 100% dropout, indices 0:35 are unchanged and indices 35:275 are all 0;
  * the vector inspected by this audit is the exact vector passed to PPO.predict();
  * the wrapper's masked-decision counters agree with the number of policy calls;
  * raw-vs-masked policy action sensitivity is measured on the same simulator state.

Run this file from the repository root through:
    .\.venv\Scripts\python.exe .\agent_b\verify_dropout_pipeline.py ...
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from agent_b_config import (
    ROOT,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
    episode,
)
from sensor_dropout import LidarBurstDropout


OBS_SIZE = 275
PRESERVED_END = 35
LIDAR_START = 35
LIDAR_END = 275
ACTION_CHANGE_TOL = 1e-9


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_array(values):
    arr = np.ascontiguousarray(values)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def max_abs(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.max(np.abs(values))) if values.size else 0.0


def mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        required=True,
        help="Existing Agent B run under results/agent_b.",
    )
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint basename without .zip.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="First N validation scenarios to audit (recommended: 5).",
    )
    parser.add_argument(
        "--dropout-fraction",
        type=float,
        required=True,
        choices=(0.0, 1.0),
        help="Stage-1 audit intentionally accepts only 0 or 1.",
    )
    parser.add_argument(
        "--dropout-burst",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--dropout-seed-base",
        type=int,
        default=2000033,
    )
    args = parser.parse_args()

    if args.dropout_burst < 1:
        parser.error("--dropout-burst must be at least 1")
    if args.dropout_seed_base < 0:
        parser.error("--dropout-seed-base must be nonnegative")

    run = run_path(args.run)
    metadata_path = run / "run.json"
    if not metadata_path.is_file():
        parser.error(f"Training metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        parser.error(
            f"Refusing to audit incomplete training run: "
            f"{metadata.get('status')}"
        )

    validation_start, validation_count = metadata["splits"]["validation"]
    if not 1 <= args.episodes <= validation_count:
        parser.error(
            f"--episodes must be between 1 and {validation_count}"
        )

    checkpoint = run / "checkpoints" / f"{args.checkpoint}.zip"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    current_versions = versions()
    for package, saved in metadata["versions"]["packages"].items():
        current = current_versions["packages"][package]
        if current.split("+")[0] != saved.split("+")[0]:
            raise RuntimeError(
                f"{package} version mismatch: saved {saved}, current {current}"
            )

    from agent_b_env import AgentBMetaDriveEnv
    from stable_baselines3 import PPO

    class AuditedAgentBMetaDriveEnv(AgentBMetaDriveEnv):
        """Capture the raw observation before the existing dropout wrapper sees it."""

        def reset(self, *a, **kw):
            obs, info = super().reset(*a, **kw)
            self.audit_raw_observation = np.asarray(obs).copy()
            return obs, info

        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            self.audit_raw_observation = np.asarray(obs).copy()
            return obs, reward, terminated, truncated, info

    config = environment_config(
        "validation",
        base=metadata["env_overrides"],
        splits=metadata["splits"],
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    pct = int(round(args.dropout_fraction * 100))
    output = (
        run
        / "verification"
        / f"pipeline_p{pct:03d}_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    # Snapshot the exact source involved in this audit.
    source_hashes = {}
    source_names = (
        "agent_b_config.py",
        "agent_b_env.py",
        "sensor_dropout.py",
        "evaluate_agent_b.py",
    )
    for name in source_names:
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, output / name)
            source_hashes[name] = sha256_file(source)

    shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)
    source_hashes[Path(__file__).name] = sha256_file(Path(__file__).resolve())

    base_env = AuditedAgentBMetaDriveEnv(config)
    env = LidarBurstDropout(
        base_env,
        target_fraction=args.dropout_fraction,
        burst_length=args.dropout_burst,
        rng_seed=args.dropout_seed_base,
    )

    model = None
    policy_rows = []
    episode_rows = []
    current_seed = None
    decision_in_episode = 0

    try:
        validate_spaces(env)
        if env.observation_space.shape != (OBS_SIZE,):
            raise RuntimeError(
                f"Expected observation shape {(OBS_SIZE,)}, "
                f"got {env.observation_space.shape}"
            )

        model = PPO.load(str(checkpoint), device="cpu")

        def audited_predict(policy_obs):
            nonlocal decision_in_episode

            decision_in_episode += 1

            policy_obs = np.asarray(policy_obs).reshape(-1).copy()
            raw_obs = np.asarray(
                base_env.audit_raw_observation
            ).reshape(-1).copy()

            if raw_obs.shape != (OBS_SIZE,):
                raise RuntimeError(
                    f"Raw observation shape changed to {raw_obs.shape}"
                )
            if policy_obs.shape != (OBS_SIZE,):
                raise RuntimeError(
                    f"Policy observation shape changed to {policy_obs.shape}"
                )

            preserved_exact = np.array_equal(
                policy_obs[:PRESERVED_END],
                raw_obs[:PRESERVED_END],
            )
            lidar_all_zero = bool(
                np.all(policy_obs[LIDAR_START:LIDAR_END] == 0.0)
            )
            whole_obs_exact = np.array_equal(policy_obs, raw_obs)

            if not preserved_exact:
                changed = np.flatnonzero(
                    policy_obs[:PRESERVED_END]
                    != raw_obs[:PRESERVED_END]
                ).tolist()
                raise RuntimeError(
                    "FAIL: dropout altered preserved indices 0:35. "
                    f"Changed local indices: {changed[:20]}"
                )

            if args.dropout_fraction == 0.0:
                if not whole_obs_exact:
                    changed = np.flatnonzero(
                        policy_obs != raw_obs
                    ).tolist()
                    raise RuntimeError(
                        "FAIL: 0% dropout changed the policy observation. "
                        f"Changed indices: {changed[:30]}"
                    )
            else:
                if not lidar_all_zero:
                    nonzero = np.flatnonzero(
                        policy_obs[LIDAR_START:LIDAR_END] != 0.0
                    ).tolist()
                    raise RuntimeError(
                        "FAIL: 100% dropout left nonzero raw-LiDAR values. "
                        f"Local LiDAR indices: {nonzero[:30]}"
                    )

            # Same simulator state; only the observation vector differs.
            raw_action = np.asarray(
                model.predict(raw_obs, deterministic=True)[0],
                dtype=np.float64,
            ).reshape(-1)
            masked_action = np.asarray(
                model.predict(policy_obs, deterministic=True)[0],
                dtype=np.float64,
            ).reshape(-1)

            action_delta = masked_action - raw_action
            changed_action = bool(
                max_abs(action_delta) > ACTION_CHANGE_TOL
            )

            policy_rows.append(
                {
                    "scenario_seed": current_seed,
                    "decision": decision_in_episode,
                    "dropout_fraction": args.dropout_fraction,
                    "preserved_0_35_exact": preserved_exact,
                    "policy_lidar_35_275_all_zero": lidar_all_zero,
                    "whole_observation_exact_raw": whole_obs_exact,
                    "raw_first35_sha256": sha256_array(
                        raw_obs[:PRESERVED_END]
                    ),
                    "policy_first35_sha256": sha256_array(
                        policy_obs[:PRESERVED_END]
                    ),
                    "raw_lidar_sha256": sha256_array(
                        raw_obs[LIDAR_START:LIDAR_END]
                    ),
                    "policy_lidar_sha256": sha256_array(
                        policy_obs[LIDAR_START:LIDAR_END]
                    ),
                    "raw_lidar_nonzero_count": int(
                        np.count_nonzero(
                            raw_obs[LIDAR_START:LIDAR_END]
                        )
                    ),
                    "policy_lidar_nonzero_count": int(
                        np.count_nonzero(
                            policy_obs[LIDAR_START:LIDAR_END]
                        )
                    ),
                    "raw_action_0": float(raw_action[0]),
                    "raw_action_1": float(raw_action[1]),
                    "policy_action_0": float(masked_action[0]),
                    "policy_action_1": float(masked_action[1]),
                    "action_max_abs_difference": max_abs(action_delta),
                    "action_changed": changed_action,
                }
            )

            # This is the exact action from the exact policy input being audited.
            return masked_action

        for seed in range(
            validation_start,
            validation_start + args.episodes,
        ):
            current_seed = seed
            decision_in_episode = 0

            this_rng_seed = args.dropout_seed_base + seed
            env.rng = np.random.default_rng(this_rng_seed)
            env.rng_seed = this_rng_seed

            before = env.statistics()
            policy_row_start = len(policy_rows)

            row = episode(
                env,
                audited_predict,
                seed,
                config["horizon"],
            )

            after = env.statistics()

            policy_calls = len(policy_rows) - policy_row_start
            policy_decisions = (
                after["actual_policy_decisions"]
                - before["actual_policy_decisions"]
            )
            masked_decisions = (
                after["actual_masked_decisions"]
                - before["actual_masked_decisions"]
            )

            if policy_calls != policy_decisions:
                raise RuntimeError(
                    "FAIL: wrapper policy-decision count does not match "
                    f"PPO callback count for seed {seed}: "
                    f"{policy_decisions} vs {policy_calls}"
                )

            if args.dropout_fraction == 0.0:
                if masked_decisions != 0:
                    raise RuntimeError(
                        f"FAIL: 0% dropout masked {masked_decisions} "
                        f"decisions on seed {seed}"
                    )
            else:
                if masked_decisions != policy_decisions:
                    raise RuntimeError(
                        "FAIL: 100% dropout did not mask every policy decision "
                        f"on seed {seed}: {masked_decisions}/{policy_decisions}"
                    )

            row.update(
                {
                    "dropout_rng_seed": this_rng_seed,
                    "policy_calls_seen_by_audit": policy_calls,
                    "wrapper_policy_decisions": policy_decisions,
                    "wrapper_masked_decisions": masked_decisions,
                    "wrapper_masked_fraction": (
                        masked_decisions / policy_decisions
                        if policy_decisions
                        else 0.0
                    ),
                }
            )
            episode_rows.append(row)

            print(
                f"PASS seed {seed}: "
                f"policy_calls={policy_calls} "
                f"masked={masked_decisions}/{policy_decisions} "
                f"success={row['success']} "
                f"route={row['route_completion']:.1%}",
                flush=True,
            )

    finally:
        env.close()

    with (output / "policy_input_audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(policy_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(policy_rows)

    with (output / "episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(episode_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(episode_rows)

    action_diffs = [
        row["action_max_abs_difference"]
        for row in policy_rows
    ]
    changed_actions = sum(
        bool(row["action_changed"])
        for row in policy_rows
    )

    total_policy_decisions = sum(
        row["wrapper_policy_decisions"]
        for row in episode_rows
    )
    total_masked_decisions = sum(
        row["wrapper_masked_decisions"]
        for row in episode_rows
    )

    summary = {
        "status": "PASS",
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "dropout_fraction": args.dropout_fraction,
        "dropout_burst": args.dropout_burst,
        "dropout_seed_base": args.dropout_seed_base,
        "validation_scenarios": [
            validation_start,
            validation_start + args.episodes - 1,
        ],
        "observation_layout": {
            "total": OBS_SIZE,
            "preserved_state_nav_and_nearby": "0:35",
            "raw_lidar": "35:275",
        },
        "policy_inputs_checked": len(policy_rows),
        "wrapper_policy_decisions": total_policy_decisions,
        "wrapper_masked_decisions": total_masked_decisions,
        "wrapper_masked_fraction": (
            total_masked_decisions / total_policy_decisions
            if total_policy_decisions
            else 0.0
        ),
        "all_preserved_0_35_exact": all(
            row["preserved_0_35_exact"]
            for row in policy_rows
        ),
        "all_policy_lidar_zero": all(
            row["policy_lidar_35_275_all_zero"]
            for row in policy_rows
        ),
        "all_whole_observation_exact_raw": all(
            row["whole_observation_exact_raw"]
            for row in policy_rows
        ),
        "action_sensitivity": {
            "policy_inputs_with_changed_action": changed_actions,
            "fraction_with_changed_action": (
                changed_actions / len(policy_rows)
                if policy_rows
                else 0.0
            ),
            "mean_max_abs_action_difference": mean(action_diffs),
            "max_abs_action_difference_seen": max(action_diffs)
            if action_diffs
            else 0.0,
        },
        "source_sha256": source_hashes,
        "versions": current_versions,
    }

    write_json(output / "verification_summary.json", summary)

    print("\nSTAGE-1 VERIFICATION PASS")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
