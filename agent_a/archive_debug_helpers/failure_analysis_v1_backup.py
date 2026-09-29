"""Population-level failure analysis for a frozen Agent A checkpoint.

This tool complements, but does not replace:
- evaluate_agent.py  -> official scoreboard
- diagnose_seed.py   -> single-scenario microscope
- failure_analysis.py -> validation-set autopsy report

Failure Analysis v1 intentionally separates raw/derived evidence from human
failure classification. The generated failure_review.csv leaves
failure_category and review_notes blank for manual review.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import shutil

import numpy as np

from agent_a_config import (
    ROOT,
    environment_config,
    run_path,
    summarize,
    validate_spaces,
    versions,
    write_json,
)


# ------------------------------------------------------------------
# NAVIGATION OBSERVATION LAYOUT
# ------------------------------------------------------------------
NAV_COLUMNS = [
    "nav1_forward",
    "nav1_right",
    "nav1_bend_radius",
    "nav1_bend_direction",
    "nav1_bend_angle",
    "nav2_forward",
    "nav2_right",
    "nav2_bend_radius",
    "nav2_bend_direction",
    "nav2_bend_angle",
]


# ------------------------------------------------------------------
# ANALYSIS CONSTANTS
# ------------------------------------------------------------------
# Agent A observation:
#   0:19   -> ego/navigation state
#   19:35  -> four nearby-vehicle slots, four values each
#   35:275 -> LiDAR cloud
OTHER_VEHICLE_START = 19
OTHER_VEHICLE_END = 35
OTHER_VEHICLE_SLOT_SIZE = 4

FULL_THROTTLE_THRESHOLD = 0.99
BRAKE_THRESHOLD = 0.0

# These are evidence-window settings, not failure labels.
REFERENCE_TRANSITION_WINDOW_STEPS = 20
TAIL_WINDOW_STEPS = 20
CURVATURE_LOOKAHEAD_M = 5.0


# ------------------------------------------------------------------
# BASIC SAFE HELPERS
# ------------------------------------------------------------------
def safe_float(value, default=np.nan):
    try:
        return float(value)
    except Exception:
        return float(default)


def safe_lane_index(lane):
    if lane is None:
        return ""

    try:
        return str(lane.index)
    except Exception:
        return str(lane)


def safe_lane_type(lane):
    if lane is None:
        return ""

    return type(lane).__name__


def wrap_to_pi(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def reference_lanes(vehicle):
    navigation = getattr(vehicle, "navigation", None)

    if navigation is None:
        return []

    lanes = getattr(navigation, "current_ref_lanes", None)

    if not lanes:
        return []

    return list(lanes)


def reference_lane_indices(vehicle):
    lanes = reference_lanes(vehicle)

    if not lanes:
        return ""

    return "|".join(
        safe_lane_index(lane)
        for lane in lanes
    )


def reference_signature(vehicle):
    return reference_lane_indices(vehicle)


def selected_reference_lane(vehicle):
    lanes = reference_lanes(vehicle)

    if not lanes:
        return None

    current_lane = getattr(vehicle, "lane", None)

    if current_lane in lanes:
        return current_lane

    return lanes[0]


def current_road_string(vehicle):
    navigation = getattr(vehicle, "navigation", None)

    if navigation is None:
        return ""

    road = getattr(navigation, "current_road", None)

    if road is None:
        return ""

    return str(road)


# ------------------------------------------------------------------
# LANE / REFERENCE GEOMETRY
# ------------------------------------------------------------------
def lane_lateral_position(lane, position):
    if lane is None:
        return np.nan

    try:
        _, lateral = lane.local_coordinates(position)
        return float(lateral)
    except Exception:
        return np.nan


def reference_geometry(vehicle):
    lane = selected_reference_lane(vehicle)

    result = {
        "reference_lane_index": safe_lane_index(lane),
        "reference_lane_type": safe_lane_type(lane),
        "reference_longitudinal_m": np.nan,
        "reference_lateral_m": np.nan,
        "reference_heading_error_rad": np.nan,
        "reference_heading_change_5m_rad": np.nan,
        "reference_curvature_proxy_rad_per_m": np.nan,
        "reference_lane_width_m": np.nan,
    }

    if lane is None:
        return result

    try:
        longitudinal, lateral = lane.local_coordinates(vehicle.position)

        longitudinal = float(longitudinal)
        lateral = float(lateral)

        result["reference_longitudinal_m"] = longitudinal
        result["reference_lateral_m"] = lateral

        lane_heading = float(
            lane.heading_theta_at(longitudinal)
        )

        result["reference_heading_error_rad"] = wrap_to_pi(
            float(vehicle.heading_theta) - lane_heading
        )

        lookahead_longitudinal = longitudinal + CURVATURE_LOOKAHEAD_M

        lane_length = getattr(lane, "length", None)

        if lane_length is not None:
            lookahead_longitudinal = min(
                lookahead_longitudinal,
                float(lane_length),
            )

        lookahead_distance = max(
            lookahead_longitudinal - longitudinal,
            0.0,
        )

        if lookahead_distance > 1e-9:
            future_heading = float(
                lane.heading_theta_at(
                    lookahead_longitudinal
                )
            )

            heading_change = wrap_to_pi(
                future_heading - lane_heading
            )

            result["reference_heading_change_5m_rad"] = (
                heading_change
            )

            result["reference_curvature_proxy_rad_per_m"] = (
                abs(heading_change)
                / lookahead_distance
            )

    except Exception:
        pass

    try:
        navigation = vehicle.navigation
        result["reference_lane_width_m"] = float(
            navigation.get_current_lane_width()
        )
    except Exception:
        pass

    return result


# ------------------------------------------------------------------
# POLICY-VISIBLE NEARBY-VEHICLE METRICS
# ------------------------------------------------------------------
def nearby_vehicle_metrics_from_observation(obs, lidar_distance):
    """Decode the 4 nearby-vehicle slots already present in Agent A's input.

    Each vehicle slot contains four normalized values:
    relative x, relative y, relative vx, relative vy.

    Empty slots are all zeros. Distances are reconstructed from the first
    two values. Because MetaDrive clips these normalized coordinates to
    [0, 1], the reconstructed distance is an approximate policy-visible
    distance rather than unrestricted ground-truth distance.
    """

    obs = np.asarray(obs, dtype=float).reshape(-1)

    if len(obs) < OTHER_VEHICLE_END:
        return {
            "observed_nearby_vehicle_count": np.nan,
            "nearest_observed_vehicle_distance_approx_m": np.nan,
        }

    slots = obs[
        OTHER_VEHICLE_START:OTHER_VEHICLE_END
    ].reshape(-1, OTHER_VEHICLE_SLOT_SIZE)

    distances = []

    for slot in slots:
        if np.allclose(
            slot,
            0.0,
            atol=1e-12,
        ):
            continue

        relative_x = (
            2.0 * float(slot[0]) - 1.0
        ) * lidar_distance

        relative_y = (
            2.0 * float(slot[1]) - 1.0
        ) * lidar_distance

        distances.append(
            math.hypot(
                relative_x,
                relative_y,
            )
        )

    return {
        "observed_nearby_vehicle_count": len(distances),
        "nearest_observed_vehicle_distance_approx_m": (
            min(distances)
            if distances
            else np.nan
        ),
    }


# ------------------------------------------------------------------
# TERMINATION / COLLISION HELPERS
# ------------------------------------------------------------------
def termination_reason(info, terminated, truncated):
    reasons = []

    if info.get("arrive_dest", False):
        reasons.append("arrive_dest")

    if info.get("crash_vehicle", False):
        reasons.append("crash_vehicle")

    if info.get("crash_object", False):
        reasons.append("crash_object")

    if info.get("crash_building", False):
        reasons.append("crash_building")

    if info.get("crash_human", False):
        reasons.append("crash_human")

    if info.get("crash_sidewalk", False):
        reasons.append("crash_sidewalk")

    if info.get("out_of_road", False):
        reasons.append("out_of_road")

    if info.get("max_step", False):
        reasons.append("max_step")

    if truncated:
        reasons.append("truncated")

    if terminated and not reasons:
        reasons.append("terminated_other")

    return "|".join(reasons)


def collision_types(flags):
    names = [
        name
        for name in (
            "crash_vehicle",
            "crash_object",
            "crash_building",
            "crash_human",
            "crash_sidewalk",
        )
        if flags.get(name, False)
    ]

    return "|".join(names)


# ------------------------------------------------------------------
# CSV WRITER
# ------------------------------------------------------------------
def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if fieldnames is None:
        if not rows:
            raise ValueError(
                f"No rows available for {path}"
            )

        fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(row)


# ------------------------------------------------------------------
# SINGLE-EPISODE FAILURE ANALYSIS
# ------------------------------------------------------------------
def analyze_episode(
    env,
    predict,
    seed,
    horizon,
):
    obs, _ = env.reset(seed=seed)

    total_reward = 0.0
    telemetry_rows = []

    event_flags = {
        "crash_vehicle": False,
        "crash_object": False,
        "crash_building": False,
        "crash_human": False,
        "crash_sidewalk": False,
        "out_of_road": False,
    }

    reference_change_count = 0
    steps_since_reference_change = 0
    distance_since_reference_change_m = 0.0

    lidar_distance = float(
        env.agent.config["lidar"]["distance"]
    )

    for step in range(1, horizon + 1):
        vehicle = env.agent

        # --------------------------------------------------------------
        # PRE-ACTION RAW STATE
        # --------------------------------------------------------------
        nav = np.asarray(
            obs[9:19],
            dtype=float,
        ).reshape(-1)

        if len(nav) != 10:
            raise RuntimeError(
                f"Expected 10 navigation values, got {len(nav)}"
            )

        pre_position = np.asarray(
            vehicle.position,
            dtype=float,
        ).copy()

        pre_speed = float(
            vehicle.speed_km_h
        )

        pre_current_lane = getattr(
            vehicle,
            "lane",
            None,
        )

        pre_ref_signature = reference_signature(
            vehicle
        )

        pre_ref_geometry = reference_geometry(
            vehicle
        )

        pre_nearby = (
            nearby_vehicle_metrics_from_observation(
                obs,
                lidar_distance,
            )
        )

        try:
            direct_nav = np.asarray(
                vehicle.navigation.get_navi_info(),
                dtype=float,
            ).reshape(-1)

            nav_matches_internal = (
                len(direct_nav) == 10
                and np.allclose(
                    nav,
                    direct_nav,
                    atol=1e-6,
                )
            )

        except Exception:
            nav_matches_internal = False

        # --------------------------------------------------------------
        # ACTION
        # --------------------------------------------------------------
        action = np.asarray(
            predict(obs),
            dtype=float,
        ).reshape(-1)

        if len(action) != 2:
            raise RuntimeError(
                "Expected a two-dimensional action, "
                f"got {action}"
            )

        next_obs, reward, terminated, truncated, info = env.step(
            action
        )

        total_reward += float(reward)

        # --------------------------------------------------------------
        # POST-ACTION STATE
        # --------------------------------------------------------------
        post_vehicle = env.agent

        post_position = np.asarray(
            post_vehicle.position,
            dtype=float,
        ).copy()

        step_distance_m = float(
            np.linalg.norm(
                post_position - pre_position
            )
        )

        post_ref_signature = reference_signature(
            post_vehicle
        )

        reference_changed = (
            post_ref_signature
            != pre_ref_signature
        )

        if reference_changed:
            reference_change_count += 1
            post_steps_since_reference_change = 0
            post_distance_since_reference_change_m = 0.0
        else:
            post_steps_since_reference_change = (
                steps_since_reference_change + 1
            )

            post_distance_since_reference_change_m = (
                distance_since_reference_change_m
                + step_distance_m
            )

        post_ref_geometry = reference_geometry(
            post_vehicle
        )

        post_nearby = (
            nearby_vehicle_metrics_from_observation(
                next_obs,
                lidar_distance,
            )
        )

        for event in event_flags:
            event_flags[event] |= bool(
                info.get(event, False)
            )

        row = {
            "scenario_seed": seed,
            "step": step,
            "route_completion_post_action": safe_float(
                info.get(
                    "route_completion",
                    np.nan,
                )
            ),
            "reward": float(reward),
            "cumulative_reward": total_reward,

            "action_steering": float(
                action[0]
            ),
            "action_throttle_brake": float(
                action[1]
            ),

            "speed_kmh_pre_action": pre_speed,
            "speed_kmh_post_action": float(
                post_vehicle.speed_km_h
            ),
            "step_distance_m": step_distance_m,

            "current_lane_pre_action": safe_lane_index(
                pre_current_lane
            ),
            "current_lane_type_pre_action": safe_lane_type(
                pre_current_lane
            ),
            "current_lane_lateral_pre_action_m": (
                lane_lateral_position(
                    pre_current_lane,
                    pre_position,
                )
            ),
            "current_road_pre_action": current_road_string(
                vehicle
            ),

            "reference_lanes_pre_action": pre_ref_signature,
            "reference_lanes_post_action": post_ref_signature,
            "reference_changed_post_action": bool(
                reference_changed
            ),
            "reference_change_count": reference_change_count,
            "steps_since_reference_change_pre_action": (
                steps_since_reference_change
            ),
            "distance_since_reference_change_pre_action_m": (
                distance_since_reference_change_m
            ),
            "steps_since_reference_change_post_action": (
                post_steps_since_reference_change
            ),
            "distance_since_reference_change_post_action_m": (
                post_distance_since_reference_change_m
            ),

            "reference_lane_index_pre_action": pre_ref_geometry[
                "reference_lane_index"
            ],
            "reference_lane_type_pre_action": pre_ref_geometry[
                "reference_lane_type"
            ],
            "reference_longitudinal_pre_action_m": pre_ref_geometry[
                "reference_longitudinal_m"
            ],
            "reference_lateral_pre_action_m": pre_ref_geometry[
                "reference_lateral_m"
            ],
            "reference_heading_error_pre_action_rad": pre_ref_geometry[
                "reference_heading_error_rad"
            ],
            "reference_heading_change_5m_pre_action_rad": pre_ref_geometry[
                "reference_heading_change_5m_rad"
            ],
            "reference_curvature_proxy_pre_action_rad_per_m": pre_ref_geometry[
                "reference_curvature_proxy_rad_per_m"
            ],
            "reference_lane_width_pre_action_m": pre_ref_geometry[
                "reference_lane_width_m"
            ],

            "reference_lane_index_post_action": post_ref_geometry[
                "reference_lane_index"
            ],
            "reference_lane_type_post_action": post_ref_geometry[
                "reference_lane_type"
            ],
            "reference_lateral_post_action_m": post_ref_geometry[
                "reference_lateral_m"
            ],
            "reference_heading_error_post_action_rad": post_ref_geometry[
                "reference_heading_error_rad"
            ],
            "reference_curvature_proxy_post_action_rad_per_m": post_ref_geometry[
                "reference_curvature_proxy_rad_per_m"
            ],

            "observed_nearby_vehicle_count_pre_action": pre_nearby[
                "observed_nearby_vehicle_count"
            ],
            "nearest_observed_vehicle_distance_pre_action_approx_m": pre_nearby[
                "nearest_observed_vehicle_distance_approx_m"
            ],
            "observed_nearby_vehicle_count_post_action": post_nearby[
                "observed_nearby_vehicle_count"
            ],
            "nearest_observed_vehicle_distance_post_action_approx_m": post_nearby[
                "nearest_observed_vehicle_distance_approx_m"
            ],

            "navigation_matches_internal": bool(
                nav_matches_internal
            ),

            "arrive_dest": bool(
                info.get(
                    "arrive_dest",
                    False,
                )
            ),
            "crash_vehicle": bool(
                info.get(
                    "crash_vehicle",
                    False,
                )
            ),
            "crash_object": bool(
                info.get(
                    "crash_object",
                    False,
                )
            ),
            "crash_building": bool(
                info.get(
                    "crash_building",
                    False,
                )
            ),
            "crash_human": bool(
                info.get(
                    "crash_human",
                    False,
                )
            ),
            "crash_sidewalk": bool(
                info.get(
                    "crash_sidewalk",
                    False,
                )
            ),
            "out_of_road": bool(
                info.get(
                    "out_of_road",
                    False,
                )
            ),
            "terminated": bool(
                terminated
            ),
            "truncated": bool(
                truncated
            ),
            "termination_reason": termination_reason(
                info,
                terminated,
                truncated,
            ),
        }

        for name, value in zip(
            NAV_COLUMNS,
            nav,
        ):
            row[name] = float(value)

        telemetry_rows.append(row)

        steps_since_reference_change = (
            post_steps_since_reference_change
        )

        distance_since_reference_change_m = (
            post_distance_since_reference_change_m
        )

        obs = next_obs

        if terminated or truncated:
            break

    if not telemetry_rows:
        raise RuntimeError(
            "No telemetry rows were collected."
        )

    # --------------------------------------------------------------
    # EPISODE SUMMARY
    # --------------------------------------------------------------
    final = telemetry_rows[-1]

    speeds = np.asarray(
        [
            row["speed_kmh_post_action"]
            for row in telemetry_rows
        ],
        dtype=float,
    )

    steering = np.asarray(
        [
            row["action_steering"]
            for row in telemetry_rows
        ],
        dtype=float,
    )

    longitudinal_actions = np.asarray(
        [
            row["action_throttle_brake"]
            for row in telemetry_rows
        ],
        dtype=float,
    )

    tail = telemetry_rows[
        -min(
            TAIL_WINDOW_STEPS,
            len(telemetry_rows),
        ):
    ]

    tail_speeds = np.asarray(
        [
            row["speed_kmh_post_action"]
            for row in tail
        ],
        dtype=float,
    )

    tail_steering = np.asarray(
        [
            row["action_steering"]
            for row in tail
        ],
        dtype=float,
    )

    tail_longitudinal = np.asarray(
        [
            row["action_throttle_brake"]
            for row in tail
        ],
        dtype=float,
    )

    success = bool(
        final["arrive_dest"]
    )

    any_collision = any(
        event_flags[name]
        for name in (
            "crash_vehicle",
            "crash_object",
            "crash_building",
            "crash_human",
            "crash_sidewalk",
        )
    )

    recent_reference_change = any(
        row["reference_changed_post_action"]
        for row in telemetry_rows[
            -min(
                REFERENCE_TRANSITION_WINDOW_STEPS,
                len(telemetry_rows),
            ):
        ]
    )

    summary = {
        "scenario_seed": seed,
        "success": success,
        "route_completion": final[
            "route_completion_post_action"
        ],
        "episode_reward": total_reward,
        "episode_length": len(
            telemetry_rows
        ),

        "termination_reason": final[
            "termination_reason"
        ],
        "collision_types": collision_types(
            event_flags
        ),

        "crash_vehicle": event_flags[
            "crash_vehicle"
        ],
        "crash_object": event_flags[
            "crash_object"
        ],
        "crash_building": event_flags[
            "crash_building"
        ],
        "crash_human": event_flags[
            "crash_human"
        ],
        "crash_sidewalk": event_flags[
            "crash_sidewalk"
        ],
        "any_collision": any_collision,
        "out_of_road": event_flags[
            "out_of_road"
        ],
        "truncated": bool(
            final["truncated"]
        ),

        "final_speed_kmh": float(
            speeds[-1]
        ),
        "mean_speed_kmh": float(
            np.mean(speeds)
        ),
        "max_speed_kmh": float(
            np.max(speeds)
        ),

        "mean_abs_steering": float(
            np.mean(
                np.abs(steering)
            )
        ),
        "mean_throttle_brake": float(
            np.mean(
                longitudinal_actions
            )
        ),
        "mean_abs_throttle_brake": float(
            np.mean(
                np.abs(
                    longitudinal_actions
                )
            )
        ),
        "braking_fraction": float(
            np.mean(
                longitudinal_actions
                < BRAKE_THRESHOLD
            )
        ),
        "full_throttle_fraction": float(
            np.mean(
                longitudinal_actions
                >= FULL_THROTTLE_THRESHOLD
            )
        ),

        "tail_mean_speed_kmh": float(
            np.mean(tail_speeds)
        ),
        "tail_mean_abs_steering": float(
            np.mean(
                np.abs(
                    tail_steering
                )
            )
        ),
        "tail_mean_throttle_brake": float(
            np.mean(
                tail_longitudinal
            )
        ),

        "final_current_lane": final[
            "current_lane_pre_action"
        ],
        "final_reference_lanes": final[
            "reference_lanes_post_action"
        ],
        "final_reference_lane_type": final[
            "reference_lane_type_post_action"
        ],
        "final_reference_lateral_m": final[
            "reference_lateral_post_action_m"
        ],
        "final_reference_heading_error_rad": final[
            "reference_heading_error_post_action_rad"
        ],
        "final_reference_curvature_proxy_rad_per_m": final[
            "reference_curvature_proxy_post_action_rad_per_m"
        ],

        "reference_change_count": reference_change_count,
        "reference_changed_within_last_20_steps": bool(
            recent_reference_change
        ),
        "steps_since_last_reference_change": final[
            "steps_since_reference_change_post_action"
        ],
        "distance_since_last_reference_change_m": final[
            "distance_since_reference_change_post_action_m"
        ],

        "observed_nearby_vehicle_count_at_end": final[
            "observed_nearby_vehicle_count_post_action"
        ],
        "nearest_observed_vehicle_distance_at_end_approx_m": final[
            "nearest_observed_vehicle_distance_post_action_approx_m"
        ],

        "navigation_matches_internal_all_steps": all(
            row["navigation_matches_internal"]
            for row in telemetry_rows
        ),
    }

    return telemetry_rows, summary


# ------------------------------------------------------------------
# FAILURE REVIEW ROW
# ------------------------------------------------------------------
def make_failure_review_row(summary):
    return {
        "scenario_seed": summary[
            "scenario_seed"
        ],
        "route_completion": summary[
            "route_completion"
        ],
        "episode_length": summary[
            "episode_length"
        ],
        "termination_reason": summary[
            "termination_reason"
        ],
        "collision_types": summary[
            "collision_types"
        ],
        "out_of_road": summary[
            "out_of_road"
        ],

        "final_speed_kmh": summary[
            "final_speed_kmh"
        ],
        "mean_speed_kmh": summary[
            "mean_speed_kmh"
        ],
        "mean_abs_steering": summary[
            "mean_abs_steering"
        ],
        "braking_fraction": summary[
            "braking_fraction"
        ],
        "full_throttle_fraction": summary[
            "full_throttle_fraction"
        ],

        "final_current_lane": summary[
            "final_current_lane"
        ],
        "final_reference_lanes": summary[
            "final_reference_lanes"
        ],
        "final_reference_lane_type": summary[
            "final_reference_lane_type"
        ],
        "final_reference_lateral_m": summary[
            "final_reference_lateral_m"
        ],
        "final_reference_heading_error_rad": summary[
            "final_reference_heading_error_rad"
        ],
        "final_reference_curvature_proxy_rad_per_m": summary[
            "final_reference_curvature_proxy_rad_per_m"
        ],

        "reference_change_count": summary[
            "reference_change_count"
        ],
        "reference_changed_within_last_20_steps": summary[
            "reference_changed_within_last_20_steps"
        ],
        "steps_since_last_reference_change": summary[
            "steps_since_last_reference_change"
        ],
        "distance_since_last_reference_change_m": summary[
            "distance_since_last_reference_change_m"
        ],

        "observed_nearby_vehicle_count_at_end": summary[
            "observed_nearby_vehicle_count_at_end"
        ],
        "nearest_observed_vehicle_distance_at_end_approx_m": summary[
            "nearest_observed_vehicle_distance_at_end_approx_m"
        ],

        # Intentionally blank. These are human interpretations, not raw facts.
        "failure_category": "",
        "review_notes": "",
    }


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    # ------------------------------------------------------------------
    # COMMAND-LINE SETTINGS
    # ------------------------------------------------------------------
    parser.add_argument(
        "--run",
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        default="final",
        help="Checkpoint basename, without .zip",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help=(
            "Number of validation episodes. "
            "Default: entire validation split."
        ),
    )

    args = parser.parse_args()

    if (
        not args.checkpoint
        or any(
            c not in (
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789_-"
            )
            for c in args.checkpoint
        )
    ):
        parser.error(
            "Use a checkpoint basename, not a path."
        )

    # ------------------------------------------------------------------
    # LOAD RUN METADATA
    # ------------------------------------------------------------------
    run = run_path(args.run)

    metadata_path = run / "run.json"

    if not metadata_path.is_file():
        parser.error(
            f"Run metadata not found: {metadata_path}"
        )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    validation_start, validation_count = (
        metadata["splits"]["validation"]
    )

    episodes = (
        validation_count
        if args.episodes is None
        else args.episodes
    )

    if not 1 <= episodes <= validation_count:
        parser.error(
            f"episodes must be between 1 and "
            f"{validation_count}"
        )

    checkpoint = (
        run
        / "checkpoints"
        / f"{args.checkpoint}.zip"
    )

    if not checkpoint.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint}"
        )

    # ------------------------------------------------------------------
    # VERIFY SOFTWARE VERSIONS
    # ------------------------------------------------------------------
    current_versions = versions()

    for package, saved in metadata[
        "versions"
    ]["packages"].items():
        current = current_versions[
            "packages"
        ][package]

        # CPU/CUDA wheel suffixes may differ across systems.
        if (
            current.split("+")[0]
            != saved.split("+")[0]
        ):
            raise RuntimeError(
                f"{package} version mismatch: "
                f"saved {saved}, current {current}"
            )

    # ------------------------------------------------------------------
    # BUILD VALIDATION ENVIRONMENT
    # ------------------------------------------------------------------
    from metadrive import MetaDriveEnv
    from stable_baselines3 import PPO

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    scenario_seeds = list(
        range(
            validation_start,
            validation_start + episodes,
        )
    )

    # ------------------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # ------------------------------------------------------------------
    stamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = (
        run
        / "failure_analysis"
        / f"{args.checkpoint}_{stamp}"
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Preserve analysis source and config.
    shutil.copy2(
        ROOT / "failure_analysis.py",
        output / "failure_analysis.py",
    )

    shutil.copy2(
        ROOT / "agent_a_config.py",
        output / "agent_a_config.py",
    )

    # ------------------------------------------------------------------
    # ANALYSIS MANIFEST
    # ------------------------------------------------------------------
    manifest = {
        "run": args.run,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "scenario_seeds": scenario_seeds,
        "deterministic": True,
        "device": "cpu",
        "versions": current_versions,
        "env_config": config,
        "split": "validation",
        "analysis_constants": {
            "full_throttle_threshold": FULL_THROTTLE_THRESHOLD,
            "brake_threshold": BRAKE_THRESHOLD,
            "reference_transition_window_steps": REFERENCE_TRANSITION_WINDOW_STEPS,
            "tail_window_steps": TAIL_WINDOW_STEPS,
            "curvature_lookahead_m": CURVATURE_LOOKAHEAD_M,
            "nearby_vehicle_distance_note": (
                "Approximate distance reconstructed from the "
                "policy-visible normalized nearby-vehicle slots."
            ),
            "failure_category_policy": (
                "failure_category and review_notes are intentionally "
                "left blank for manual review."
            ),
        },
        "status": "started",
    }

    write_json(
        output / "analysis.json",
        manifest,
    )

    # ------------------------------------------------------------------
    # LOAD MODEL
    # ------------------------------------------------------------------
    env = MetaDriveEnv(config)

    all_telemetry = []
    episode_summaries = []
    failure_review_rows = []

    try:
        validate_spaces(env)

        model = PPO.load(
            str(checkpoint),
            env=env,
            device="cpu",
        )

        def predict(obs):
            return model.predict(
                obs,
                deterministic=True,
            )[0]

        # --------------------------------------------------------------
        # RUN VALIDATION SCENARIOS
        # --------------------------------------------------------------
        for seed in scenario_seeds:
            telemetry_rows, episode_summary = analyze_episode(
                env=env,
                predict=predict,
                seed=seed,
                horizon=config["horizon"],
            )

            all_telemetry.extend(
                telemetry_rows
            )

            episode_summaries.append(
                episode_summary
            )

            if not episode_summary["success"]:
                failure_review_rows.append(
                    make_failure_review_row(
                        episode_summary
                    )
                )

            print(
                f"Seed {seed}: "
                f"success={episode_summary['success']} | "
                f"route={episode_summary['route_completion']:.1%} | "
                f"termination={episode_summary['termination_reason']} | "
                f"collision={episode_summary['any_collision']} | "
                f"offroad={episode_summary['out_of_road']} | "
                f"ref_changes={episode_summary['reference_change_count']}",
                flush=True,
            )

    finally:
        env.close()

    # ------------------------------------------------------------------
    # SAVE RAW / DERIVED DATA
    # ------------------------------------------------------------------
    write_csv(
        output / "step_telemetry.csv",
        all_telemetry,
    )

    write_csv(
        output / "episode_summary.csv",
        episode_summaries,
    )

    failure_review_fields = [
        "scenario_seed",
        "route_completion",
        "episode_length",
        "termination_reason",
        "collision_types",
        "out_of_road",
        "final_speed_kmh",
        "mean_speed_kmh",
        "mean_abs_steering",
        "braking_fraction",
        "full_throttle_fraction",
        "final_current_lane",
        "final_reference_lanes",
        "final_reference_lane_type",
        "final_reference_lateral_m",
        "final_reference_heading_error_rad",
        "final_reference_curvature_proxy_rad_per_m",
        "reference_change_count",
        "reference_changed_within_last_20_steps",
        "steps_since_last_reference_change",
        "distance_since_last_reference_change_m",
        "observed_nearby_vehicle_count_at_end",
        "nearest_observed_vehicle_distance_at_end_approx_m",
        "failure_category",
        "review_notes",
    ]

    write_csv(
        output / "failure_review.csv",
        failure_review_rows,
        fieldnames=failure_review_fields,
    )

    # ------------------------------------------------------------------
    # OFFICIAL-STYLE SUMMARY
    # ------------------------------------------------------------------
    summary = summarize(
        episode_summaries
    )

    summary["failed_episodes"] = int(
        sum(
            not row["success"]
            for row in episode_summaries
        )
    )

    summary["successful_episodes"] = int(
        sum(
            row["success"]
            for row in episode_summaries
        )
    )

    summary["failure_review_rows"] = len(
        failure_review_rows
    )

    write_json(
        output / "summary.json",
        summary,
    )

    # ------------------------------------------------------------------
    # COMPLETE MANIFEST
    # ------------------------------------------------------------------
    manifest["status"] = "complete"

    manifest["outputs"] = {
        "step_telemetry": "step_telemetry.csv",
        "episode_summary": "episode_summary.csv",
        "failure_review": "failure_review.csv",
        "summary": "summary.json",
    }

    write_json(
        output / "analysis.json",
        manifest,
    )

    # ------------------------------------------------------------------
    # FINAL STATUS
    # ------------------------------------------------------------------
    print(
        "\nFailure analysis complete.",
        flush=True,
    )

    print(
        json.dumps(
            summary,
            indent=2,
        ),
        flush=True,
    )

    print(
        f"\nOutput directory: {output}",
        flush=True,
    )

    print(
        "\nTool roles:",
        flush=True,
    )

    print(
        "  Evaluator       = scoreboard",
        flush=True,
    )

    print(
        "  Failure Analysis = autopsy report",
        flush=True,
    )

    print(
        "  Diagnose Seed   = microscope",
        flush=True,
    )


if __name__ == "__main__":
    main()
