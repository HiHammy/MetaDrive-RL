import numpy as np

from metadrive.envs.metadrive_env import MetaDriveEnv


config = MetaDriveEnv.default_config()

config["use_render"] = False
config["traffic_density"] = 0.30
config["num_scenarios"] = 1
config["start_seed"] = 0

# Explicitly include the 4 closest surrounding vehicles.
config["vehicle_config"]["lidar"]["num_others"] = 4

env = MetaDriveEnv(config)

try:
    obs, info = env.reset()

    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step([0.0, 0.0])

    print("\n================ OBSERVATION LAYOUT ================")
    print("Full observation shape:", obs.shape)

    # Default state/navigation section.
    print("\nState/navigation [0:19]:")
    print(np.round(obs[0:19], 3))

    # Four surrounding cars x four values each.
    print("\nNearby vehicles [19:35]:")
    print(np.round(obs[19:35], 3))

    print("\nPer-vehicle blocks:")
    for i in range(4):
        start = 19 + 4 * i
        block = obs[start:start + 4]

        print(
            f"Vehicle {i+1}: "
            f"rel_x={block[0]:.3f}, "
            f"rel_y={block[1]:.3f}, "
            f"rel_vx={block[2]:.3f}, "
            f"rel_vy={block[3]:.3f}"
        )

    print("\nLiDAR section shape:", obs[35:].shape)

finally:
    env.close()