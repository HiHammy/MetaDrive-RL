import argparse
import json
import time

from agent_a_config import environment_config, run_path, validate_spaces
from metadrive import MetaDriveEnv
from metadrive.examples import expert


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--playback-speed", type=float, default=1.0)

    args = parser.parse_args()

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    config.update(
        use_render=True,
        start_seed=args.seed,
        num_scenarios=1,
        window_size=(1280, 720),
    )

    env = MetaDriveEnv(config)

    try:
        validate_spaces(env)

        obs, _ = env.reset(seed=args.seed)

        print()
        print("=" * 70)
        print(f"METADRIVE EXPERT | SEED {args.seed}")
        print("=" * 70)
        print("Start recording now.")
        print("Episode begins in 5 seconds...")
        print()

        time.sleep(5)

        step_period = (
            config["decision_repeat"]
            * config["physics_world_step_size"]
        ) / args.playback_speed

        target_time = time.perf_counter()
        total_reward = 0.0

        for step in range(1, int(config["horizon"]) + 1):

            action = expert(env.agent)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)

            target_time += step_period

            time.sleep(
                max(
                    0.0,
                    target_time - time.perf_counter(),
                )
            )

            if terminated or truncated:
                print()
                print(
                    f"ENDED | "
                    f"steps={step} | "
                    f"success={bool(info.get('arrive_dest', False))} | "
                    f"collision={bool(info.get('crash_vehicle', False))} | "
                    f"offroad={bool(info.get('out_of_road', False))} | "
                    f"route={float(info.get('route_completion', 0.0)):.3%} | "
                    f"reward={total_reward:.2f}"
                )
                break

        print()
        print("Stop recording.")

        time.sleep(3)

    finally:
        env.close()


if __name__ == "__main__":
    main()