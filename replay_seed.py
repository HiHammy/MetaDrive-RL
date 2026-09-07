import sys

from metadrive import MetaDriveEnv
from metadrive.examples import expert


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

config = {
    "use_render": True,
    "map": 3,
    "traffic_density": 0.10,
    "start_seed": 0,
    "num_scenarios": 100,
    "horizon": 3000,
}

env = MetaDriveEnv(config)

obs, info = env.reset(seed=seed)

print(f"\nReplaying seed {seed}\n")

try:
    while True:
        action = expert(env.agent)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print("\n========== RESULT ==========")
            print("Seed:", seed)
            print("Arrived:", info.get("arrive_dest"))
            print("Crash vehicle:", info.get("crash_vehicle"))
            print("Out of road:", info.get("out_of_road"))
            print("Route completion:", info.get("route_completion"))
            print("Episode reward:", info.get("episode_reward"))
            input("\nPress Enter to close...")
            break

finally:
    env.close()