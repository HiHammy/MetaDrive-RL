import csv

from metadrive import MetaDriveEnv
from metadrive.examples import expert


NUM_SEEDS = 100

config = {
    "use_render": False,
    "map": 3,
    "traffic_density": 0.10,
    "start_seed": 0,
    "num_scenarios": NUM_SEEDS,

    # Prevent one badly stuck episode from running forever.
    "horizon": 3000,

    # Keep MetaDrive's console output reasonably quiet.
    "log_level": 30,
}


env = MetaDriveEnv(config)

results = []

try:
    for seed in range(NUM_SEEDS):
        obs, info = env.reset(seed=seed)

        episode_reward = 0.0
        steps = 0

        while True:
            # MetaDrive's built-in pretrained PPO expert chooses the action.
            action = expert(env.agent)

            obs, reward, terminated, truncated, info = env.step(action)

            episode_reward += float(reward)
            steps += 1

            if terminated or truncated:
                break

        if info.get("arrive_dest", False):
            outcome = "success"
        elif info.get("crash_vehicle", False):
            outcome = "crash_vehicle"
        elif info.get("out_of_road", False):
            outcome = "out_of_road"
        elif truncated or info.get("max_step", False):
            outcome = "max_step"
        else:
            outcome = "other_failure"

        route_completion = float(info.get("route_completion", 0.0))

        results.append(
            {
                "seed": seed,
                "outcome": outcome,
                "route_completion": route_completion,
                "episode_reward": episode_reward,
                "episode_length": steps,
            }
        )

        print(
            f"Seed {seed:2d} | "
            f"{outcome:13s} | "
            f"route={route_completion:6.1%} | "
            f"reward={episode_reward:8.1f} | "
            f"steps={steps}"
        )

finally:
    env.close()


successes = sum(r["outcome"] == "success" for r in results)
crashes = sum(r["outcome"] == "crash_vehicle" for r in results)
offroad = sum(r["outcome"] == "out_of_road" for r in results)
max_steps = sum(r["outcome"] == "max_step" for r in results)

mean_completion = sum(r["route_completion"] for r in results) / len(results)
mean_reward = sum(r["episode_reward"] for r in results) / len(results)


print("\n================ SUMMARY ================")
print(f"Episodes:               {len(results)}")
print(f"Successful:             {successes}")
print(f"Success rate:           {successes / len(results):.1%}")
print(f"Crash vehicle:          {crashes}")
print(f"Out of road:            {offroad}")
print(f"Max-step / stuck:       {max_steps}")
print(f"Mean route completion:  {mean_completion:.1%}")
print(f"Mean episode reward:    {mean_reward:.1f}")


output_file = "expert_eval_map3_traffic010.csv"

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"\nSaved results to: {output_file}")