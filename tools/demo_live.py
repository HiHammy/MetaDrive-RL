import time
import numpy as np

from metadrive import MetaDriveEnv
from metadrive.examples import expert


# Presentation sequence
DEMO_RUNS = [
    (0,  "SUCCESS CASE"),
    (80, "FAILURE CASE 1"),
    (34, "FAILURE CASE 2"),
]

config = {
    "use_render": True,
    "map": 3,
    "traffic_density": 0.10,
    "start_seed": 0,
    "num_scenarios": 100,
    "horizon": 3000,
}

env = MetaDriveEnv(config)


try:
    for demo_number, (seed, label) in enumerate(DEMO_RUNS, start=1):

        obs, info = env.reset(seed=seed)

        step = 0
        episode_reward = 0.0

        print("\n")
        print("=" * 75)
        print(f" DEMO {demo_number}/3 — {label} — SEED {seed}")
        print("=" * 75)
        print(f"Observation shape: {obs.shape}")
        print()
        print(
            "   STEP | SPEED | STEER  | THROTTLE/BRAKE | REWARD | ROUTE  | LIDAR MIN"
        )
        print("-" * 75)

        while True:

            # MetaDrive's pretrained PPO expert chooses an action
            action = expert(env.agent)

            obs, reward, terminated, truncated, info = env.step(action)

            step += 1
            episode_reward += float(reward)

            # Last 240 observation values are the default LiDAR observation
            lidar = obs[-240:]

            # Print approximately every 60 simulation steps
            if step % 60 == 0:
                print(
                    f"{step:7d} | "
                    f"{info.get('velocity', 0):5.1f} | "
                    f"{float(action[0]):+6.3f} | "
                    f"{float(action[1]):+14.3f} | "
                    f"{float(reward):+6.3f} | "
                    f"{float(info.get('route_completion', 0)):6.1%} | "
                    f"{float(np.min(lidar)):9.3f}"
                )

            if terminated or truncated:

                if info.get("arrive_dest", False):
                    outcome = "SUCCESS — ARRIVED AT DESTINATION"
                elif info.get("crash_vehicle", False):
                    outcome = "FAILURE — VEHICLE COLLISION"
                elif info.get("out_of_road", False):
                    outcome = "FAILURE — LEFT ROAD"
                elif info.get("max_step", False) or truncated:
                    outcome = "FAILURE — MAX STEPS / STUCK"
                else:
                    outcome = "OTHER TERMINATION"

                print()
                print("=" * 75)
                print(" FINAL RESULT")
                print("=" * 75)
                print(f"Outcome:          {outcome}")
                print(f"Seed:             {seed}")
                print(f"Steps:            {step}")
                print(f"Route completion: {float(info.get('route_completion', 0)):.1%}")
                print(f"Episode reward:   {episode_reward:.1f}")
                print(f"Crash vehicle:    {info.get('crash_vehicle', False)}")
                print(f"Out of road:      {info.get('out_of_road', False)}")
                print("=" * 75)

                if demo_number < len(DEMO_RUNS):
                    print("\nNext demo starting in 2 seconds...")
                    time.sleep(2)

                break

finally:
    env.close()


print("\nAll three demonstration runs complete.")
input("Press Enter to exit...")