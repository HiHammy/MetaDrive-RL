"""Evaluate frozen Agent B checkpoints with ALL perception features removed.

Diagnostic mask:
    0:19    ego/navigation         unchanged
    19:35   nearby-vehicle block   set to 0.0
    35:275  raw LiDAR              set to 0.0

Equivalent mask:
    19:275 = 0.0

This is evaluation only. It does not train or modify checkpoints.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import gymnasium as gym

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
EGO_NAV_END = 19
PERCEPTION_START = 19
PERCEPTION_END = 275


class AllPerceptionAblation(gym.Wrapper):
    """Zero observation indices 19:275 and preserve 0:19 exactly."""

    def __init__(self, env):
        super().__init__(env)
        self._last_raw = None
        self._last_masked = None

    @staticmethod
    def _mask(obs):
        raw = np.asarray(obs).reshape(-1)
        if raw.shape != (OBS_SIZE,):
            raise RuntimeError(
                f"Expected {OBS_SIZE}-value observation, got {raw.shape}"
            )
        masked = raw.copy()
        masked[PERCEPTION_START:PERCEPTION_END] = 0.0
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
        return {
            "ego_nav_0_19_exact": bool(
                np.array_equal(raw[:EGO_NAV_END], masked[:EGO_NAV_END])
            ),
            "all_perception_19_275_zero": bool(
                np.all(masked[PERCEPTION_START:PERCEPTION_END] == 0.0)
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--smoke-audit",
        action="store_true",
        help="Assert exact mask semantics on every policy input.",
    )
    args = parser.parse_args()

    run = run_path(args.run)
    metadata_path = run / "run.json"
    if not metadata_path.is_file():
        parser.error(f"Missing training metadata: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        parser.error(f"Training run is not complete: {metadata.get('status')}")

    validation_start, validation_count = metadata["splits"]["validation"]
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
        f"{args.checkpoint}_allperception19_275_zero_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)
    for name in ("agent_b_config.py", "agent_b_env.py"):
        shutil.copy2(ROOT / name, output / name)

    record = {
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "split": "validation",
        "scenario_seeds": list(
            range(validation_start, validation_start + args.episodes)
        ),
        "deterministic_policy": True,
        "device": "cpu",
        "versions": current,
        "env_config": config,
        "observation_ablation": {
            "type": "all_perception_zero",
            "masked_python_slice": "19:275",
            "mask_value": 0.0,
            "preserved_ego_nav_slice": "0:19",
        },
        "status": "started",
    }
    write_json(output / "evaluation.json", record)

    base_env = AgentBMetaDriveEnv(config)
    env = AllPerceptionAblation(base_env)
    rows = []
    audit_rows = []

    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), device="cpu")

        def predict(obs):
            if args.smoke_audit:
                audit = env.audit_exactness()
                if not all(audit.values()):
                    raise RuntimeError(f"Mask semantics failed: {audit}")
                audit_rows.append(audit)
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
                    writer = csv.DictWriter(
                        handle, fieldnames=list(row)
                    )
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
    summary["observation_ablation"] = record["observation_ablation"]

    if args.smoke_audit:
        summary["smoke_audit"] = {
            "policy_inputs_checked": len(audit_rows),
            "all_ego_nav_0_19_exact": all(
                r["ego_nav_0_19_exact"] for r in audit_rows
            ),
            "all_perception_19_275_zero": all(
                r["all_perception_19_275_zero"] for r in audit_rows
            ),
        }

    write_json(output / "summary.json", summary)
    record["status"] = "complete"
    record["summary"] = summary
    write_json(output / "evaluation.json", record)

    print("\n" + json.dumps(summary, indent=2))
    print(f"Validation saved: {output}")


if __name__ == "__main__":
    main()
