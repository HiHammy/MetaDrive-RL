from metadrive import MetaDriveEnv
from metadrive.examples import expert
import numpy as np

SEED = 80

config = {
    "use_render": True,
    "map": 3,
    "traffic_density": 0.10,
    "start_seed": 0,
    "num_scenarios": 100,
    "horizon": 3000,
}

env = MetaDriveEnv(config)

obs, info = env.reset(seed=SEED)

print("Observation shape:", obs.shape)
print("Replaying seed:", SEED)
print()

step = 0
episode_reward = 0.0

try:
    while True:
        action = expert(env.agent)

        obs, reward, terminated, truncated, info = env.step(action)

        episode_reward += float(reward)
        step += 1

        # Print roughly every 60 simulation steps
        if step % 60 == 0:
            lidar = obs[-240:]

            print(
                f"step={step:4d} | "
                f"speed={info.get('velocity', 0):5.1f} | "
                f"steer={action[0]:+.3f} | "
                f"throttle/brake={action[1]:+.3f} | "
                f"reward={reward:+.3f} | "
                f"route={info.get('route_completion', 0):6.1%} | "
                f"lidar_min={np.min(lidar):.3f}"
            )

        if terminated or truncated:
            print("\n========== FINAL ==========")
            print("Arrived:", info.get("arrive_dest"))
            print("Crash:", info.get("crash_vehicle"))
            print("Out of road:", info.get("out_of_road"))
            print("Route completion:", info.get("route_completion"))
            print("Total reward:", episode_reward)
            input("\nPress Enter to close...")
            break

finally:
    env.close()