import json
import time
from pathlib import Path

from agent_a_config import environment_config, run_path, validate_spaces

RUN = "a_speedcap40_batch256_3m_s0"
CHECKPOINT = "agent_a_1003520_steps"
SEEDS = [1000, 1024, 1021]

run = run_path(RUN)
metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))

from metadrive import MetaDriveEnv
from stable_baselines3 import PPO

config = environment_config(
    "validation", metadata["env_overrides"], metadata["splits"]
)

config.update(
    use_render=True,
    start_seed=1000,
    num_scenarios=50,
    window_size=(1280, 720),
)

env = MetaDriveEnv(config)
model = PPO.load(
    str(run / "checkpoints" / f"{CHECKPOINT}.zip"),
    device="cpu"
)

try:
    validate_spaces(env)

    for i, seed in enumerate(SEEDS, start=1):
        print(f"\n===== VIDEO {i}/3 | SEED {seed} =====", flush=True)

        obs, _ = env.reset(seed=seed)
        reward_total = 0.0

        step_period = (
            config["decision_repeat"] *
            config["physics_world_step_size"]
        )

        target_time = time.perf_counter()

        for step in range(1, config["horizon"] + 1):
            action, _ = model.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)
            reward_total += float(reward)

            target_time += step_period
            time.sleep(max(0.0, target_time - time.perf_counter()))

            if terminated or truncated:
                print(
                    f"Seed {seed} ended | "
                    f"steps={step} | "
                    f"success={bool(info.get('arrive_dest', False))} | "
                    f"collision={bool(info.get('crash_vehicle', False))} | "
                    f"offroad={bool(info.get('out_of_road', False))} | "
                    f"route={float(info.get('route_completion', 0.0)):.1%} | "
                    f"reward={reward_total:.2f}",
                    flush=True,
                )

                time.sleep(3.0)
                break

finally:
    env.close()