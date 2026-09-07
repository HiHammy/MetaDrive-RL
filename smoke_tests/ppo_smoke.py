import time

from metadrive.envs.metadrive_env import MetaDriveEnv
from stable_baselines3 import PPO


config = {
    "use_render": False,
    "num_scenarios": 10,
    "start_seed": 0,
    "traffic_density": 0.1,
    "horizon": 1000,
    "vehicle_config": {
        "lidar": {
            "num_others": 4,
        }
    },
}

env = MetaDriveEnv(config)

model = PPO(
    "MlpPolicy",
    env,
    device="cpu",
    verbose=1,
    seed=0,
)

print("\n=== PPO SMOKE TEST START ===")
start = time.time()

model.learn(total_timesteps=4096)

elapsed = time.time() - start

print("\n=== PPO SMOKE TEST COMPLETE ===")
print(f"Elapsed: {elapsed:.1f} seconds")
print(f"Training FPS: {4096 / elapsed:.1f}")

model.save("ppo_smoke")
env.close()