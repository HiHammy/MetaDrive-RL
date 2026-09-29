import argparse
import json
import numpy as np

from agent_a_config import environment_config, run_path, validate_spaces
#from metadrive import MetaDriveEnv
from agent_a_env import AgentAMetaDriveEnv
from stable_baselines3 import PPO


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        required=True,
        help="Run directory name under results/agent_a",
    )

    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint name without .zip (default: final)",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of validation episodes. Default = full validation split.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    run_name = args.run
    run = run_path(run_name)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    validation_start, validation_count = (
        metadata["splits"]["validation"]
    )

    if args.episodes is None:
        episodes = validation_count
    else:
        episodes = min(args.episodes, validation_count)

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )
    config.update(use_render=False)

    #env = MetaDriveEnv(config)
    env = AgentAMetaDriveEnv(config)

    try:
        validate_spaces(env)

        checkpoint_path = (
            run / "checkpoints" / f"{args.checkpoint}.zip"
        )

        model = PPO.load(
            str(checkpoint_path),
            device="cpu",
        )

        actions = []

        for seed in range(
            validation_start,
            validation_start + episodes,
        ):
            obs, _ = env.reset(seed=seed)

            for _ in range(int(config["horizon"])):
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                action = np.asarray(
                    action,
                    dtype=float,
                ).reshape(-1)

                longitudinal = float(action[1])
                actions.append(longitudinal)

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                if terminated or truncated:
                    break

        a = np.asarray(actions, dtype=float)

        full = int(np.sum(a >= 0.99))
        reduced = int(
            np.sum((a >= 0.0) & (a < 0.99))
        )
        braking = int(np.sum(a < 0.0))

        print()
        print(f"Run: {run_name}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Validation episodes: {episodes}")
        print()

        print(
            "Decisions | Full throttle | Reduced + | "
            "Braking | Mean action | Min action"
        )
        print("-" * 90)

        print(
            f"{len(a):>9} | "
            f"{full:>7}/{len(a):<7} | "
            f"{reduced:>9} | "
            f"{braking:>7} | "
            f"{np.mean(a):>11.4f} | "
            f"{np.min(a):>10.4f}"
        )

        print()
        print(
            f"Full throttle: {100.0 * full / len(a):.2f}%"
        )
        print(
            f"Reduced positive: {100.0 * reduced / len(a):.2f}%"
        )
        print(
            f"Braking: {100.0 * braking / len(a):.2f}%"
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()