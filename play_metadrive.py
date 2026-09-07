from metadrive import MetaDriveEnv

config = {
    "use_render": True,
    "manual_control": True,
    "map": 3,
    "traffic_density": 0.12,
    "num_scenarios": 20,
}

env = MetaDriveEnv(config)

obs, info = env.reset()

while True:
    obs, reward, terminated, truncated, info = env.step([0, 0])

    if terminated or truncated:
        print("Episode ended:", info)
        obs, info = env.reset()