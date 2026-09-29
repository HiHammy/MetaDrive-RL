"""Fresh confirmation evaluation. Does not access reserved final-test seeds."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import shutil

from agent_a_config import (
    ROOT, environment_config, run_path, versions, write_json,
    validate_spaces, episode, summarize,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--start-seed", type=int, default=1050)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()

    end_seed = args.start_seed + args.episodes - 1

    # Safety guards: keep development confirmation completely separate
    # from the reserved 2000-2099 final test set.
    if args.start_seed < 1050:
        parser.error("Confirmation seeds must start at 1050 or later.")
    if end_seed >= 2000:
        parser.error("STOP: this would enter the reserved final-test range.")
    if args.episodes < 1:
        parser.error("episodes must be >= 1")

    run = run_path(args.run)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))

    checkpoint = run / "checkpoints" / (args.checkpoint + ".zip")
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    current = versions()
    for package, saved in metadata["versions"]["packages"].items():
        if current["packages"][package].split("+")[0] != saved.split("+")[0]:
            raise RuntimeError(
                f'{package} version mismatch: saved {saved}, '
                f'current {current["packages"][package]}'
            )

    from metadrive import MetaDriveEnv
    from stable_baselines3 import PPO

    # Start from the exact environment saved with this training run.
    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    # Only change the scenario range.
    config["start_seed"] = args.start_seed
    config["num_scenarios"] = args.episodes

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (
        run
        / "confirmation_evaluation"
        / f'{args.checkpoint}_{args.start_seed}_{end_seed}_{stamp}'
    )
    output.mkdir(parents=True, exist_ok=False)

    shutil.copy2(ROOT / "evaluate_confirmation.py",
                 output / "evaluate_confirmation.py")
    shutil.copy2(ROOT / "agent_a_config.py",
                 output / "agent_a_config.py")

    write_json(
        output / "evaluation.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "scenario_seeds": list(
                range(args.start_seed, args.start_seed + args.episodes)
            ),
            "deterministic": True,
            "device": "cpu",
            "versions": current,
            "env_config": config,
            "split": "fresh_confirmation",
            "status": "started",
        },
    )

    env = MetaDriveEnv(config)
    rows = []

    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), env=env, device="cpu")
        predict = lambda obs: model.predict(obs, deterministic=True)[0]

        with (output / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = None

            for seed in range(
                args.start_seed,
                args.start_seed + args.episodes,
            ):
                row = episode(env, predict, seed, config["horizon"])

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
    write_json(output / "summary.json", summary)

    record = json.loads(
        (output / "evaluation.json").read_text(encoding="utf-8")
    )
    record["status"] = "complete"
    write_json(output / "evaluation.json", record)

    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(f"Confirmation saved: {output}", flush=True)


if __name__ == "__main__":
    main()
