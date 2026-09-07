"""Watch one saved Agent A checkpoint drive in a live MetaDrive window."""
import argparse
import json
import time

from agent_a_config import environment_config, run_path, validate_spaces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed relative to simulated time.")
    parser.add_argument("--show-lidar", action="store_true")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("speed must be positive")

    run = run_path(args.run)
    metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
    validation_start, validation_count = metadata["splits"]["validation"]
    if not validation_start <= args.seed < validation_start + validation_count:
        parser.error(
            f"seed must be a validation seed from {validation_start} "
            f"through {validation_start + validation_count - 1}"
        )

    checkpoint = run / "checkpoints" / f"{args.checkpoint}.zip"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    from metadrive import MetaDriveEnv
    from stable_baselines3 import PPO

    config = environment_config(
        "validation", metadata["env_overrides"], metadata["splits"]
    )
    config.update(
        use_render=True,
        start_seed=args.seed,
        num_scenarios=1,
        window_size=(1280, 720),
    )
    config["vehicle_config"]["show_lidar"] = args.show_lidar

    env = MetaDriveEnv(config)
    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), device="cpu")
        obs, _ = env.reset(seed=args.seed)
        reward_total = 0.0
        target_time = time.perf_counter()
        step_period = (
            config["decision_repeat"] * config["physics_world_step_size"]
        ) / args.speed

        print(
            f"Watching {args.checkpoint} on validation seed {args.seed} "
            f"at {args.speed:g}x speed. Press Ctrl+C to stop.",
            flush=True,
        )
        for step in range(1, config["horizon"] + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            reward_total += float(reward)

            target_time += step_period
            time.sleep(max(0.0, target_time - time.perf_counter()))

            if terminated or truncated:
                print(
                    f"Episode ended after {step} steps | "
                    f"success={bool(info.get('arrive_dest', False))} | "
                    f"vehicle_collision={bool(info.get('crash_vehicle', False))} | "
                    f"offroad={bool(info.get('out_of_road', False))} | "
                    f"route={float(info.get('route_completion', 0.0)):.1%} | "
                    f"reward={reward_total:.2f}",
                    flush=True,
                )
                time.sleep(2.0)
                break
        else:
            print("Playback reached the configured horizon.", flush=True)
    except KeyboardInterrupt:
        print("\nPlayback stopped by user.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
