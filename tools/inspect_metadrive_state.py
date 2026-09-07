import numpy as np

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.vehicle.base_vehicle import BaseVehicle


env = MetaDriveEnv(
    {
        "use_render": False,
        "traffic_density": 0.30,
        "num_scenarios": 1,
        "start_seed": 0,
    }
)

try:
    obs, info = env.reset()

    for _ in range(10):
        obs, reward, terminated, truncated, info = env.step([0.0, 0.0])

    ego = env.current_track_agent

    all_vehicles = env.engine.get_objects(
        filter=lambda obj: isinstance(obj, BaseVehicle)
    )

    print("\n================ AGENT OBSERVATION ================")
    print("Observation shape:", obs.shape)
    print("Observation dtype:", obs.dtype)
    print("First 20 values:", np.round(obs[:20], 3))

    print("\n================ EGO GROUND TRUTH =================")
    print("Ego ID:", ego.id)
    print("Position [x, y] (m):", np.round(ego.position, 3))
    print("Velocity [vx, vy] (m/s):", np.round(ego.velocity, 3))
    print("Speed (km/h):", round(float(ego.speed_km_h), 3))

    print("\n================ TRAFFIC GROUND TRUTH =============")
    print("Total vehicle objects:", len(all_vehicles))

    nearby = []

    for vehicle_id, vehicle in all_vehicles.items():
        if vehicle is ego:
            continue

        rel_position = np.asarray(vehicle.position) - np.asarray(ego.position)
        distance = float(np.linalg.norm(rel_position))
        rel_velocity = np.asarray(vehicle.velocity) - np.asarray(ego.velocity)

        nearby.append(
            (distance, vehicle_id, vehicle, rel_position, rel_velocity)
        )

    nearby.sort(key=lambda x: x[0])

    for i, (distance, vehicle_id, vehicle, rel_position, rel_velocity) in enumerate(nearby[:5], 1):
        print(f"\nNearby vehicle #{i}")
        print("  ID:", vehicle_id)
        print("  True position:", np.round(vehicle.position, 3))
        print("  True velocity:", np.round(vehicle.velocity, 3))
        print("  Distance from ego (m):", round(distance, 3))
        print("  Relative position:", np.round(rel_position, 3))
        print("  Relative velocity:", np.round(rel_velocity, 3))

finally:
    env.close()