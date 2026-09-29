"""Frozen-checkpoint speed-cap diagnostic. Final test scenarios are intentionally inaccessible here."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import shutil
from copy import deepcopy

from agent_a_config import (
    ROOT,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
    episode,
    summarize,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint basename, without .zip",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--max-speed-kmh",
        type=float,
        required=True,
        help="Evaluation-only maximum speed cap in km/h.",
    )
    args = parser.parse_args()

    if not args.checkpoint or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in args.checkpoint
    ):
        parser.error("Use a checkpoint basename, not a path.")

    if args.max_speed_kmh <= 0:
        parser.error("--max-speed-kmh must be greater than 0.")

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    start_seed, count = metadata["splits"]["validation"]

    if not 1 <= args.episodes <= count:
        parser.error(f"episodes must be between 1 and {count}")

    checkpoint = run / "checkpoints" / (args.checkpoint + ".zip")

    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    current = versions()

    for package, saved in metadata["versions"]["packages"].items():
        # CPU/CUDA wheel suffixes may differ across operating systems.
        if current["packages"][package].split("+")[0] != saved.split("+")[0]:
            raise RuntimeError(
                f'{package} version mismatch: saved {saved}, '
                f'current {current["packages"][package]}'
            )

    from metadrive import MetaDriveEnv
    from stable_baselines3 import PPO

    # Build the exact normal validation configuration first.
    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    # Keep the official evaluator untouched. This diagnostic changes exactly
    # one environment field: the default agent's maximum speed.
    config = deepcopy(config)

    try:
        baseline_max_speed = config["agent_configs"]["default_agent"][
            "max_speed_km_h"
        ]
    except KeyError as exc:
        raise RuntimeError(
            "Expected max speed at "
            "config['agent_configs']['default_agent']['max_speed_km_h']; "
            "refusing to guess a different configuration path."
        ) from exc

    if float(baseline_max_speed) != 40.0:
        raise RuntimeError(
            f"Expected the saved baseline max_speed_km_h to be 40, "
            f"but found {baseline_max_speed}. Refusing to continue."
        )

    config["agent_configs"]["default_agent"]["max_speed_km_h"] = (
        args.max_speed_kmh
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    cap_label = f"{args.max_speed_kmh:g}".replace(".", "p")

    output = (
        run
        / "speed_cap_evaluation"
        / f"{args.checkpoint}_max{cap_label}kmh_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        ROOT / "evaluate_speed_cap.py",
        output / "evaluate_speed_cap.py",
    )
    shutil.copy2(
        ROOT / "agent_a_config.py",
        output / "agent_a_config.py",
    )

    write_json(
        output / "evaluation.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "scenario_seeds": list(
                range(start_seed, start_seed + args.episodes)
            ),
            "deterministic": True,
            "device": "cpu",
            "versions": current,
            "env_config": config,
            "split": "validation",
            "diagnostic": "speed_cap",
            "baseline_max_speed_km_h": baseline_max_speed,
            "applied_max_speed_km_h": args.max_speed_kmh,
            "status": "started",
        },
    )

    env = MetaDriveEnv(config)
    rows = []

    try:
        validate_spaces(env)

        model = PPO.load(
            str(checkpoint),
            env=env,
            device="cpu",
        )

        predict = lambda obs: model.predict(
            obs,
            deterministic=True,
        )[0]

        with (output / "episodes.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = None

            for seed in range(
                start_seed,
                start_seed + args.episodes,
            ):
                row = episode(
                    env,
                    predict,
                    seed,
                    config["horizon"],
                )

                if writer is None:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=list(row),
                    )
                    writer.writeheader()

                writer.writerow(row)
                handle.flush()
                rows.append(row)

                print(
                    f"Seed {seed}: "
                    f"success={row['success']} "
                    f"collision={row['any_collision']} "
                    f"offroad={row['out_of_road']} "
                    f"route={row['route_completion']:.1%} "
                    f"reward={row['episode_reward']:.2f}",
                    flush=True,
                )

    finally:
        env.close()

    summary = summarize(rows)

    write_json(
        output / "summary.json",
        summary,
    )

    record = json.loads(
        (output / "evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    record["status"] = "complete"
    write_json(
        output / "evaluation.json",
        record,
    )

    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(
        f"Speed-cap validation saved: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
