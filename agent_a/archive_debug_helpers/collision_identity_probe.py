import argparse
import csv
import json
import math

import numpy as np

from agent_a_config import environment_config, run_path, validate_spaces


STATE_FEATURES = 19
SLOT_SIZE = 4
WINDOW_SECONDS = 3.0
SLOT_MATCH_TOL = 1e-4


def relative_state(ego, other):
    position = np.asarray(
        ego.convert_to_local_coordinates(
            other.position,
            ego.position,
        ),
        dtype=float,
    )

    velocity = np.asarray(
        ego.convert_to_local_coordinates(
            other.velocity_km_h,
            ego.velocity_km_h,
        ),
        dtype=float,
    )

    return position, velocity


def collision_vehicles(env):
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    from metadrive.utils.utils import get_object_from_node

    ego = env.agent

    result = env.engine.physics_world.dynamic_world.contactTest(
        ego.chassis.node(),
        True,
    )

    candidates = {}

    for contact in result.getContacts():
        for node in (contact.getNode0(), contact.getNode1()):
            try:
                obj = get_object_from_node(node)
            except Exception:
                continue

            if isinstance(obj, BaseVehicle) and obj is not ego:
                candidates[id(obj)] = obj

    return list(candidates.values())


def expected_slot_values(
    position,
    velocity,
    lidar_distance,
    max_speed_kmh,
):
    return np.clip(
        np.asarray(
            [
                ((position[0] / lidar_distance) + 1.0) / 2.0,
                ((position[1] / lidar_distance) + 1.0) / 2.0,
                ((velocity[0] / max_speed_kmh) + 1.0) / 2.0,
                ((velocity[1] / max_speed_kmh) + 1.0) / 2.0,
            ],
            dtype=float,
        ),
        0.0,
        1.0,
    )


def make_snapshot(env, obs, action, step):
    ego = env.agent

    obs_object = next(iter(env.observations.values()))

    detected_objects = set(
        getattr(obs_object, "detected_objects", None) or []
    )

    lidar_sensor = env.engine.get_sensor("lidar")

    surrounding_vehicles = list(
        lidar_sensor.get_surrounding_vehicles(detected_objects)
    )

    surrounding_vehicles.sort(
        key=lambda vehicle: np.linalg.norm(
            np.asarray(vehicle.position, dtype=float)
            - np.asarray(ego.position, dtype=float)
        )
    )

    num_others = int(ego.config["lidar"]["num_others"])
    slot_vehicles = surrounding_vehicles[:num_others]

    lidar_distance = float(ego.config["lidar"]["distance"])
    max_speed_kmh = float(ego.max_speed_km_h)

    active = {}

    for vehicle in env.engine.traffic_manager.vehicles:
        if vehicle is ego:
            continue

        position, velocity = relative_state(ego, vehicle)

        slot_index = None

        for index, slot_vehicle in enumerate(
            slot_vehicles,
            start=1,
        ):
            if vehicle is slot_vehicle:
                slot_index = index
                break

        slot_match_max_abs_diff = None

        if slot_index is not None:
            start = STATE_FEATURES + (slot_index - 1) * SLOT_SIZE
            stop = start + SLOT_SIZE

            actual = np.asarray(
                obs[start:stop],
                dtype=float,
            )

            expected = expected_slot_values(
                position=position,
                velocity=velocity,
                lidar_distance=lidar_distance,
                max_speed_kmh=max_speed_kmh,
            )

            slot_match_max_abs_diff = float(
                np.max(np.abs(actual - expected))
            )

        active[id(vehicle)] = {
            "forward_m": float(position[0]),
            "lateral_m": float(position[1]),
            "distance_m": float(np.linalg.norm(position)),
            "rel_v_forward_kmh": float(velocity[0]),
            "rel_v_lateral_kmh": float(velocity[1]),
            "in_surrounding_object_set": vehicle in detected_objects,
            "nearby_slot": slot_index,
            "slot_match_max_abs_diff": slot_match_max_abs_diff,
        }

    num_lasers = int(ego.config["lidar"]["num_lasers"])

    lidar_values = np.asarray(
        obs[-num_lasers:],
        dtype=float,
    )

    angles = (
        np.arange(num_lasers, dtype=float)
        * (360.0 / num_lasers)
    )

    signed_angles = (angles + 180.0) % 360.0 - 180.0

    front = np.abs(signed_angles) <= 15.0
    front_left = (
        (signed_angles > 15.0)
        & (signed_angles <= 45.0)
    )
    front_right = (
        (signed_angles >= -45.0)
        & (signed_angles < -15.0)
    )

    return {
        "step": step,
        "ego_speed_kmh": float(ego.speed_km_h),
        "steering": float(action[0]),
        "throttle_brake": float(action[1]),
        "front_lidar_min_m": float(
            np.min(lidar_values[front]) * lidar_distance
        ),
        "front_left_lidar_min_m": float(
            np.min(lidar_values[front_left]) * lidar_distance
        ),
        "front_right_lidar_min_m": float(
            np.min(lidar_values[front_right]) * lidar_distance
        ),
        "active": active,
    }


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="final")
    args = parser.parse_args()

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    validation_start, validation_count = (
        metadata["splits"]["validation"]
    )

    checkpoint = run / "checkpoints" / f"{args.checkpoint}.zip"

    #from metadrive import MetaDriveEnv
    from agent_a_env import AgentAMetaDriveEnv
    from stable_baselines3 import PPO

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )
    config.update(use_render=False)

    decision_dt = (
        float(config["decision_repeat"])
        * float(config["physics_world_step_size"])
    )

    window_steps = int(
        round(WINDOW_SECONDS / decision_dt)
    )

    print(
        f"Decision interval: {decision_dt:.3f} s"
    )
    print(
        f"Continuous pre-impact window: "
        f"{window_steps} decisions = {WINDOW_SECONDS:.1f} s"
    )

    #env = MetaDriveEnv(config)
    env = AgentAMetaDriveEnv(config)

    trace_rows = []
    summary_rows = []
    collision_seeds = []

    try:
        validate_spaces(env)

        model = PPO.load(
            str(checkpoint),
            env=env,
            device="cpu",
        )

        def agent_action(obs):
            return model.predict(
                obs,
                deterministic=True,
            )[0]

        end_seed = validation_start + validation_count

        print(
            f"Running validation seeds "
            f"{validation_start}-{end_seed - 1} sequentially..."
        )

        for seed in range(validation_start, end_seed):
            obs, _ = env.reset(seed=seed)

            history = []

            for step in range(
                1,
                int(config["horizon"]) + 1,
            ):
                action = np.asarray(
                    agent_action(obs),
                    dtype=float,
                ).reshape(-1)

                history.append(
                    make_snapshot(
                        env=env,
                        obs=obs,
                        action=action,
                        step=step,
                    )
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                if info.get("crash_vehicle", False):
                    targets = collision_vehicles(env)

                    collision_seeds.append(seed)

                    print(
                        f"Seed {seed}: collision step={step} | "
                        f"route={100.0 * float(info.get('route_completion', 0.0)):.1f}% | "
                        f"targets={len(targets)}"
                    )

                    if len(targets) != 1:
                        print(
                            "  WARNING: ambiguous collision target."
                        )
                        break

                    target = targets[0]
                    target_key = id(target)

                    start_step = max(
                        1,
                        step - window_steps + 1,
                    )

                    episode_rows = []

                    for snap in history[start_step - 1:step]:
                        vehicle = snap["active"].get(target_key)

                        time_before_impact = (
                            (step - snap["step"] + 1)
                            * decision_dt
                        )

                        if vehicle is not None:
                            bearing_deg = math.degrees(
                                math.atan2(
                                    vehicle["lateral_m"],
                                    vehicle["forward_m"],
                                )
                            )
                        else:
                            bearing_deg = None

                        slot_verified = (
                            vehicle is not None
                            and vehicle["nearby_slot"] is not None
                            and vehicle[
                                "slot_match_max_abs_diff"
                            ] is not None
                            and vehicle[
                                "slot_match_max_abs_diff"
                            ] <= SLOT_MATCH_TOL
                        )

                        row = {
                            "scenario_seed": seed,
                            "collision_step": step,
                            "route_completion": float(
                                info.get(
                                    "route_completion",
                                    np.nan,
                                )
                            ),
                            "trace_step": snap["step"],
                            "time_before_impact_s": float(
                                time_before_impact
                            ),
                            "target_active": vehicle is not None,
                            "target_in_surrounding_object_set": (
                                vehicle[
                                    "in_surrounding_object_set"
                                ]
                                if vehicle is not None
                                else False
                            ),
                            "nearby_slot": (
                                vehicle["nearby_slot"]
                                if vehicle is not None
                                else None
                            ),
                            "slot_verified": slot_verified,
                            "slot_match_max_abs_diff": (
                                vehicle[
                                    "slot_match_max_abs_diff"
                                ]
                                if vehicle is not None
                                else None
                            ),
                            "target_forward_m": (
                                vehicle["forward_m"]
                                if vehicle is not None
                                else None
                            ),
                            "target_lateral_m": (
                                vehicle["lateral_m"]
                                if vehicle is not None
                                else None
                            ),
                            "target_distance_m": (
                                vehicle["distance_m"]
                                if vehicle is not None
                                else None
                            ),
                            "target_bearing_deg": bearing_deg,
                            "target_rel_v_forward_kmh": (
                                vehicle[
                                    "rel_v_forward_kmh"
                                ]
                                if vehicle is not None
                                else None
                            ),
                            "target_rel_v_lateral_kmh": (
                                vehicle[
                                    "rel_v_lateral_kmh"
                                ]
                                if vehicle is not None
                                else None
                            ),
                            "ego_speed_kmh": snap[
                                "ego_speed_kmh"
                            ],
                            "steering": snap["steering"],
                            "throttle_brake": snap[
                                "throttle_brake"
                            ],
                            "full_throttle": (
                                snap["throttle_brake"] >= 0.99
                            ),
                            "braking": (
                                snap["throttle_brake"] < 0.0
                            ),
                            "front_lidar_min_m": snap[
                                "front_lidar_min_m"
                            ],
                            "front_left_lidar_min_m": snap[
                                "front_left_lidar_min_m"
                            ],
                            "front_right_lidar_min_m": snap[
                                "front_right_lidar_min_m"
                            ],
                        }

                        trace_rows.append(row)
                        episode_rows.append(row)

                    valid = [
                        row
                        for row in episode_rows
                        if row["target_active"]
                    ]

                    slots = [
                        row["nearby_slot"]
                        for row in valid
                    ]

                    slot_changes = sum(
                        slots[i] != slots[i - 1]
                        for i in range(1, len(slots))
                    )

                    lateral_values = [
                        float(row["target_lateral_m"])
                        for row in valid
                    ]

                    lateral_sign_crossing = (
                        bool(lateral_values)
                        and min(lateral_values) < 0.0
                        and max(lateral_values) > 0.0
                    )

                    throttle_values = [
                        float(row["throttle_brake"])
                        for row in episode_rows
                    ]

                    distance_values = [
                        float(row["target_distance_m"])
                        for row in valid
                    ]

                    summary_rows.append(
                        {
                            "scenario_seed": seed,
                            "collision_step": step,
                            "route_completion": float(
                                info.get(
                                    "route_completion",
                                    np.nan,
                                )
                            ),
                            "window_samples": len(
                                episode_rows
                            ),
                            "target_active_steps": len(
                                valid
                            ),
                            "surrounding_steps": sum(
                                bool(
                                    row[
                                        "target_in_surrounding_object_set"
                                    ]
                                )
                                for row in episode_rows
                            ),
                            "explicit_slot_steps": sum(
                                row["nearby_slot"] is not None
                                for row in episode_rows
                            ),
                            "verified_slot_steps": sum(
                                bool(row["slot_verified"])
                                for row in episode_rows
                            ),
                            "full_throttle_steps": sum(
                                bool(row["full_throttle"])
                                for row in episode_rows
                            ),
                            "braking_steps": sum(
                                bool(row["braking"])
                                for row in episode_rows
                            ),
                            "min_throttle_brake": min(
                                throttle_values
                            ),
                            "max_throttle_brake": max(
                                throttle_values
                            ),
                            "slot_changes": slot_changes,
                            "starting_slot": (
                                slots[0]
                                if slots
                                else None
                            ),
                            "ending_slot": (
                                slots[-1]
                                if slots
                                else None
                            ),
                            "lateral_sign_crossing": (
                                lateral_sign_crossing
                            ),
                            "min_target_distance_m": (
                                min(distance_values)
                                if distance_values
                                else None
                            ),
                            "start_forward_m": (
                                valid[0]["target_forward_m"]
                                if valid
                                else None
                            ),
                            "start_lateral_m": (
                                valid[0]["target_lateral_m"]
                                if valid
                                else None
                            ),
                            "end_forward_m": (
                                valid[-1]["target_forward_m"]
                                if valid
                                else None
                            ),
                            "end_lateral_m": (
                                valid[-1]["target_lateral_m"]
                                if valid
                                else None
                            ),
                        }
                    )

                    break

                if terminated or truncated:
                    break

    finally:
        env.close()

    trace_csv = run / "collision_continuous_trace.csv"
    summary_csv = run / "collision_continuous_summary.csv"
    summary_json = run / "collision_continuous_summary.json"

    write_csv(trace_csv, trace_rows)
    write_csv(summary_csv, summary_rows)

    total_rows = len(trace_rows)

    summary_json.write_text(
        json.dumps(
            {
                "run": args.run,
                "checkpoint": args.checkpoint,
                "decision_interval_seconds": decision_dt,
                "window_seconds": WINDOW_SECONDS,
                "validation_episodes": validation_count,
                "collision_episode_count": len(
                    collision_seeds
                ),
                "collision_seeds": collision_seeds,
                "continuous_trace_rows": total_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("===== CONTINUOUS 3-SECOND SUMMARY =====")
    print(
        "Seed | FullThrottle | Brake | SlotChanges | "
        "SlotCoverage | Verified | CrossedCenter"
    )
    print("-" * 82)

    for row in summary_rows:
        print(
            f"{row['scenario_seed']:>4} | "
            f"{row['full_throttle_steps']:>2}/{row['window_samples']:<2}        | "
            f"{row['braking_steps']:>2}/{row['window_samples']:<2}  | "
            f"{row['slot_changes']:>3}         | "
            f"{row['explicit_slot_steps']:>2}/{row['window_samples']:<2}         | "
            f"{row['verified_slot_steps']:>2}/{row['window_samples']:<2}      | "
            f"{str(row['lateral_sign_crossing']):>5}"
        )

    print()
    print(
        "Total pre-impact rows:",
        total_rows,
    )

    print(
        "Full-throttle rows:",
        sum(
            row["full_throttle_steps"]
            for row in summary_rows
        ),
        "/",
        total_rows,
    )

    print(
        "Braking rows:",
        sum(
            row["braking_steps"]
            for row in summary_rows
        ),
        "/",
        total_rows,
    )

    print(
        "Explicit-slot rows:",
        sum(
            row["explicit_slot_steps"]
            for row in summary_rows
        ),
        "/",
        total_rows,
    )

    print(
        "Verified-slot rows:",
        sum(
            row["verified_slot_steps"]
            for row in summary_rows
        ),
        "/",
        total_rows,
    )

    print()
    print("Saved:")
    print(trace_csv)
    print(summary_csv)
    print(summary_json)


if __name__ == "__main__":
    main()
