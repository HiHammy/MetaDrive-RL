import json
import time

from agent_a_config import environment_config, run_path, validate_spaces
from metadrive import MetaDriveEnv
from stable_baselines3 import PPO


PLAYLIST = [
    ("a_risk4m_w05_2m_s0", "final", 1008, "S0 - SUCCESS"),
    ("a_risk4m_w05_2m_s0", "final", 1003, "S0 - COLLISION"),
    ("a_risk4m_w05_2m_s0", "final", 1004, "S0 - OFF ROAD"),
    ("a_risk4m_w05_2m_s0", "final", 1007, "S0 - COLLISION"),
    ("a_risk4m_w05_2m_s2", "final", 1007, "S2 - SUCCESS"),
]

PLAYBACK_SPEED = 1.0
BETWEEN_EPISODES_SECONDS = 3.0


print()
print("==========================================")
print("AGENT A RISK-REWARD VIDEO PLAYLIST")
print("==========================================")
print(f"{len(PLAYLIST)} clips")
print()
print("Start your screen recording now.")
print("First clip begins in 5 seconds...")
print()

time.sleep(5.0)


for index, (run_name, checkpoint_name, seed, label) in enumerate(
    PLAYLIST,
    start=1,
):
    print()
    print("=" * 70)
    print(
        f"VIDEO {index}/{len(PLAYLIST)} | "
        f"{label} | RUN={run_name} | SEED={seed}"
    )
    print("=" * 70)

    run = run_path(run_name)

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
        start_seed=seed,
        num_scenarios=1,
        window_size=(1280, 720),
    )

    env = MetaDriveEnv(config)

    checkpoint = (
        run
        / "checkpoints"
        / f"{checkpoint_name}.zip"
    )

    model = PPO.load(
        str(checkpoint),
        device="cpu",
    )

    try:
        validate_spaces(env)

        obs, _ = env.reset(seed=seed)

        reward_total = 0.0

        step_period = (
            config["decision_repeat"]
            * config["physics_world_step_size"]
        ) / PLAYBACK_SPEED

        target_time = time.perf_counter()

        for step in range(
            1,
            int(config["horizon"]) + 1,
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
                    f"ENDED | "
                    f"steps={step} | "
                    f"success={bool(info.get('arrive_dest', False))} | "
                    f"collision={bool(info.get('crash_vehicle', False))} | "
                    f"offroad={bool(info.get('out_of_road', False))} | "
                    f"route={float(info.get('route_completion', 0.0)):.1%} | "
                    f"reward={reward_total:.2f}",
                    flush=True,
                )

                time.sleep(BETWEEN_EPISODES_SECONDS)
                break

    finally:
        env.close()


print()
print("==========================================")
print("PLAYLIST COMPLETE")
print("Stop your screen recording.")
print("==========================================")