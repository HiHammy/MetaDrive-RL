"""Watch one saved Agent A checkpoint drive in a live MetaDrive window."""

import argparse
import json
import time

from agent_a_config import (
    environment_config,
    run_path,
    validate_spaces,
    episode,
)
from agent_a_env import AgentAMetaDriveEnv


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--seed", type=int, default=1000)

    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed relative to simulated time.",
    )

    parser.add_argument("--show-lidar", action="store_true")

    parser.add_argument(
        "--replay-validation-history",
        action="store_true",
        help=(
            "Replay validation seeds preceding the requested seed using the "
            "same frozen policy before rendering the target episode. "
            "This reproduces the sequential validation history used by "
            "evaluate_agent.py."
        ),
    )

    args = parser.parse_args()

    if args.speed <= 0:
        parser.error("speed must be positive")

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    validation_start, validation_count = (
        metadata["splits"]["validation"]
    )

    validation_end = validation_start + validation_count

    if not validation_start <= args.seed < validation_end:
        parser.error(
            f"seed must be a validation seed from "
            f"{validation_start} through {validation_end - 1}"
        )

    checkpoint = (
        run
        / "checkpoints"
        / f"{args.checkpoint}.zip"
    )

    if not checkpoint.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint}"
        )

    from stable_baselines3 import PPO

    # Start from the exact saved validation environment configuration.
    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    # Rendering is the only visualization-specific change.
    config.update(
        use_render=True,
        window_size=(1280, 720),
    )

    config["vehicle_config"]["show_lidar"] = (
        args.show_lidar
    )

    # IMPORTANT:
    # Use the same project-specific environment as training/evaluation.
    env = AgentAMetaDriveEnv(config)

    try:
        validate_spaces(env)

        model = PPO.load(
            str(checkpoint),
            device="cpu",
        )

        predict = lambda obs: model.predict(
            obs,
            deterministic=True,
        )[0]

        # --------------------------------------------------------------
        # REPLAY EARLIER VALIDATION HISTORY
        # --------------------------------------------------------------
        if args.replay_validation_history:
            if args.seed > validation_start:
                print(
                    f"Replaying validation history "
                    f"{validation_start} through {args.seed - 1}...",
                    flush=True,
                )

                for replay_seed in range(
                    validation_start,
                    args.seed,
                ):
                    episode(
                        env,
                        predict,
                        replay_seed,
                        config["horizon"],
                    )

                print(
                    "Validation-history replay complete.",
                    flush=True,
                )

        # --------------------------------------------------------------
        # TARGET EPISODE
        # --------------------------------------------------------------
        obs, _ = env.reset(seed=args.seed)

        reward_total = 0.0

        target_time = time.perf_counter()

        step_period = (
            config["decision_repeat"]
            * config["physics_world_step_size"]
        ) / args.speed

        print(
            f"\nWatching {args.checkpoint} on validation "
            f"seed {args.seed} at {args.speed:g}x speed.",
            flush=True,
        )

        if args.replay_validation_history:
            print(
                "Sequential validation history: ENABLED",
                flush=True,
            )
        else:
            print(
                "Sequential validation history: DISABLED",
                flush=True,
            )

        print(
            "Press Ctrl+C to stop.",
            flush=True,
        )

        for step in range(
            1,
            config["horizon"] + 1,
        ):
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            reward_total += float(reward)

            target_time += step_period

            time.sleep(
                max(
                    0.0,
                    target_time - time.perf_counter(),
                )
            )

            if terminated or truncated:
                print(
                    f"\nEpisode ended after {step} steps | "
                    f"success="
                    f"{bool(info.get('arrive_dest', False))} | "
                    f"vehicle_collision="
                    f"{bool(info.get('crash_vehicle', False))} | "
                    f"sidewalk="
                    f"{bool(info.get('crash_sidewalk', False))} | "
                    f"offroad="
                    f"{bool(info.get('out_of_road', False))} | "
                    f"yellow="
                    f"{bool(env.agent.on_yellow_continuous_line)} | "
                    f"white="
                    f"{bool(env.agent.on_white_continuous_line)} | "
                    f"on_lane="
                    f"{bool(env.agent.on_lane)} | "
                    f"route="
                    f"{float(info.get('route_completion', 0.0)):.1%} | "
                    f"reward={reward_total:.2f}",
                    flush=True,
                )

                time.sleep(2.0)
                break

        else:
            print(
                "Playback reached the configured horizon.",
                flush=True,
            )

    except KeyboardInterrupt:
        print(
            "\nPlayback stopped by user.",
            flush=True,
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()