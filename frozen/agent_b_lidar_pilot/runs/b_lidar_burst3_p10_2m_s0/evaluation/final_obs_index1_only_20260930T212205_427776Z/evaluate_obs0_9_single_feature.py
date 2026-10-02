"""Agent B diagnostic: preserve ONE feature from observation indices 0..8.

For condition index_i_only:
    preserve observation[i]
    zero every other observation element (0:275)

This tests whether any single feature inside 0:9 is sufficient by itself to
support the dropout-trained policy.

Evaluation only: no training, no checkpoint edits, validation seeds only.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import gymnasium as gym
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

OBS_SIZE = 275

FEATURE_LABELS = {
    0: "left_road_boundary_distance",
    1: "right_road_boundary_distance",
    2: "heading_error_to_reference_lane",
    3: "normalized_speed",
    4: "current_steering",
    5: "previous_action_0",
    6: "previous_action_1",
    7: "yaw_rate",
    8: "lateral_lane_position",
}


class SingleFeatureAblation(gym.Wrapper):
    def __init__(self, env, keep_index):
        super().__init__(env)
        if keep_index not in FEATURE_LABELS:
            raise ValueError(keep_index)
        self.keep_index = keep_index
        self._last_raw = None
        self._last_masked = None

    def _mask(self, obs):
        raw = np.asarray(obs).reshape(-1)
        if raw.shape != (OBS_SIZE,):
            raise RuntimeError(
                f"Expected {OBS_SIZE}-value observation, got {raw.shape}"
            )
        masked = np.zeros_like(raw)
        masked[self.keep_index] = raw[self.keep_index]
        return masked

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        raw = np.asarray(obs).reshape(-1).copy()
        masked = self._mask(raw)
        self._last_raw = raw
        self._last_masked = masked
        return masked, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        raw = np.asarray(obs).reshape(-1).copy()
        masked = self._mask(raw)
        self._last_raw = raw
        self._last_masked = masked
        return masked, reward, terminated, truncated, info

    def audit_exactness(self):
        raw = np.asarray(self._last_raw)
        masked = np.asarray(self._last_masked)

        preserved_exact = bool(
            masked[self.keep_index] == raw[self.keep_index]
        )

        other = masked.copy()
        other[self.keep_index] = 0.0
        all_others_zero = bool(np.all(other == 0.0))

        return {
            "preserved_index_exact": preserved_exact,
            "all_other_indices_zero": all_others_zero,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--keep-index", required=True, type=int, choices=range(9))
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--smoke-audit", action="store_true")
    args = parser.parse_args()

    keep_index = args.keep_index
    feature_label = FEATURE_LABELS[keep_index]

    run = run_path(args.run)
    metadata_path = run / "run.json"
    if not metadata_path.is_file():
        parser.error(f"Missing training metadata: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        parser.error(f"Training run is not complete: {metadata.get('status')}")

    validation_start, validation_count = metadata["splits"]["validation"]
    if [validation_start, validation_count] != [1000, 50]:
        raise RuntimeError(
            f"Unexpected validation split: {[validation_start, validation_count]}"
        )

    if not 1 <= args.episodes <= validation_count:
        parser.error(f"--episodes must be 1..{validation_count}")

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
    output = (
        run / "evaluation" /
        f"{args.checkpoint}_obs_index{keep_index}_only_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)
    for name in ("agent_b_config.py", "agent_b_env.py"):
        shutil.copy2(ROOT / name, output / name)

    record = {
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "split": "validation",
        "scenario_seeds": list(
            range(validation_start, validation_start + args.episodes)
        ),
        "deterministic_policy": True,
        "device": "cpu",
        "single_feature_condition": {
            "keep_index": keep_index,
            "feature_label": feature_label,
            "all_other_indices_zero": True,
        },
        "versions": current,
        "env_config": config,
        "status": "started",
    }
    write_json(output / "evaluation.json", record)

    base_env = AgentBMetaDriveEnv(config)
    env = SingleFeatureAblation(base_env, keep_index)
    rows = []
    audit_count = 0

    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), device="cpu")

        def predict(obs):
            nonlocal audit_count
            if args.smoke_audit:
                audit = env.audit_exactness()
                if not all(audit.values()):
                    raise RuntimeError(f"Mask semantics failed: {audit}")
                audit_count += 1
            return model.predict(obs, deterministic=True)[0]

        with (output / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = None
            for seed in range(
                validation_start,
                validation_start + args.episodes,
            ):
                row = episode(env, predict, seed, config["horizon"])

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
                    f"reward={row['episode_reward']:.2f}",
                    flush=True,
                )
    finally:
        env.close()

    summary = summarize(rows)
    summary["keep_index"] = keep_index
    summary["feature_label"] = feature_label

    if args.smoke_audit:
        summary["smoke_audit"] = {
            "policy_inputs_checked": audit_count,
            "mask_semantics_passed": True,
        }

    write_json(output / "summary.json", summary)
    record["status"] = "complete"
    record["summary"] = summary
    write_json(output / "evaluation.json", record)

    print("\n" + json.dumps(summary, indent=2))
    print(f"Validation saved: {output}")


if __name__ == "__main__":
    main()
