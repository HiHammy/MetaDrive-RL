"""Step-by-step navigation diagnostic for Agent A versus MetaDrive's expert.

Use --replay-validation-history to reproduce the same sequential validation
history used by evaluate_agent.py / failure_analysis.py before recording the
target seed.
"""

import argparse
import csv
import json

import numpy as np

from agent_a_config import environment_config, run_path, validate_spaces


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
# BASIC HELPERS
# ------------------------------------------------------------------
def safe_lane_index(lane):
    if lane is None:
        return ""
    try:
        return str(lane.index)
    except Exception:
        return str(lane)


def reference_lane_indices(vehicle):
    navigation = getattr(vehicle, "navigation", None)
    if navigation is None:
        return ""

    lanes = getattr(navigation, "current_ref_lanes", None)
    if not lanes:
        return ""

    return "|".join(safe_lane_index(lane) for lane in lanes)


def get_lateral_position(vehicle):
    lane = getattr(vehicle, "lane", None)
    if lane is None:
        return np.nan

    try:
        _, lateral = lane.local_coordinates(vehicle.position)
        return float(lateral)
    except Exception:
        return np.nan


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


# ------------------------------------------------------------------
# VALIDATION-HISTORY REPLAY
# ------------------------------------------------------------------
def replay_validation_history(env, action_function, start_seed, target_seed, horizon):
    """Replay earlier validation seeds without saving telemetry."""

    if target_seed <= start_seed:
        return

    print(
        f"  replaying validation history {start_seed} through {target_seed - 1}...",
        flush=True,
    )

    for seed in range(start_seed, target_seed):
        obs, _ = env.reset(seed=seed)

        for _step in range(1, horizon + 1):
            action = np.asarray(action_function(obs), dtype=float).reshape(-1)

            if len(action) != 2:
                raise RuntimeError(
                    f"Expected two-dimensional action, got {action}"
                )

            obs, _reward, terminated, truncated, _info = env.step(action)

            if terminated or truncated:
                break
        else:
            raise RuntimeError(
                f"Replay seed {seed} did not terminate within horizon."
            )

    print("  validation-history replay complete.", flush=True)


# ------------------------------------------------------------------
# TARGET-SEED DIAGNOSTIC
# ------------------------------------------------------------------
def run_controller(env, controller_name, action_function, seed, horizon, output_csv):
    obs, _ = env.reset(seed=seed)

    rows = []
    total_reward = 0.0

    for step in range(1, horizon + 1):
        vehicle = env.agent

        nav = np.asarray(obs[9:19], dtype=float)

        if len(nav) != 10:
            raise RuntimeError(f"Expected 10 navigation values, got {len(nav)}")

        direct_nav = np.asarray(
            vehicle.navigation.get_navi_info(), dtype=float
        ).reshape(-1)

        nav_matches_internal = (
            len(direct_nav) == 10
            and np.allclose(nav, direct_nav, atol=1e-6)
        )

        pre_speed = float(vehicle.speed_km_h)
        pre_lateral = get_lateral_position(vehicle)
        pre_lane = safe_lane_index(getattr(vehicle, "lane", None))
        pre_ref_lanes = reference_lane_indices(vehicle)

        action = np.asarray(action_function(obs), dtype=float).reshape(-1)

        if len(action) != 2:
            raise RuntimeError(
                f"Expected two-dimensional action, got {action}"
            )

        obs, reward, terminated, truncated, info = env.step(action)

        post_vehicle = env.agent

        post_on_lane = bool(getattr(post_vehicle, "on_lane", False))
        post_on_white_continuous_line = bool(
            getattr(post_vehicle, "on_white_continuous_line", False)
        )
        post_on_yellow_continuous_line = bool(
            getattr(post_vehicle, "on_yellow_continuous_line", False)
        )
        post_on_broken_line = bool(
            getattr(post_vehicle, "on_broken_line", False)
        )

        total_reward += float(reward)

        row = {
            "controller": controller_name,
            "seed": seed,
            "step": step,
            "action_steering": float(action[0]),
            "action_throttle_brake": float(action[1]),
            "speed_kmh_pre_action": pre_speed,
            "lateral_position_pre_action": pre_lateral,
            "lane_pre_action": pre_lane,
            "reference_lanes_pre_action": pre_ref_lanes,
            "navigation_matches_internal": bool(nav_matches_internal),
            "route_completion_post_action": float(
                info.get("route_completion", np.nan)
            ),
            "on_lane_post_action": post_on_lane,
            "on_white_continuous_line_post_action": (
                post_on_white_continuous_line
            ),
            "on_yellow_continuous_line_post_action": (
                post_on_yellow_continuous_line
            ),
            "on_broken_line_post_action": post_on_broken_line,
            "reward": float(reward),
            "cumulative_reward": total_reward,
            "arrive_dest": bool(info.get("arrive_dest", False)),
            "crash_vehicle": bool(info.get("crash_vehicle", False)),
            "crash_object": bool(info.get("crash_object", False)),
            "crash_building": bool(info.get("crash_building", False)),
            "crash_human": bool(info.get("crash_human", False)),
            "crash_sidewalk": bool(info.get("crash_sidewalk", False)),
            "out_of_road": bool(info.get("out_of_road", False)),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": termination_reason(
                info, terminated, truncated
            ),
        }

        for name, value in zip(NAV_COLUMNS, nav):
            row[name] = float(value)

        rows.append(row)

        if terminated or truncated:
            break

    if not rows:
        raise RuntimeError("No diagnostic rows were collected.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    final = rows[-1]
    all_nav_match = all(r["navigation_matches_internal"] for r in rows)

    print(
        f"{controller_name}: "
        f"steps={len(rows)} | "
        f"success={final['arrive_dest']} | "
        f"vehicle_collision={final['crash_vehicle']} | "
        f"offroad={final['out_of_road']} | "
        f"route={final['route_completion_post_action']:.1%} | "
        f"reward={total_reward:.2f}"
    )

    print(
        f"  final lane={final['lane_pre_action']} | "
        f"reference lanes={final['reference_lanes_pre_action']} | "
        f"termination={final['termination_reason']}"
    )

    print(
        f"  observation navigation matches MetaDrive internal values: "
        f"{all_nav_match}"
    )
    print(f"  saved: {output_csv}")


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run", required=True)

    parser.add_argument(
        "--checkpoint",
        default="agent_a_409600_steps",
        help="Checkpoint basename without .zip",
    )

    parser.add_argument("--seed", type=int, default=1008)

    parser.add_argument(
        "--replay-validation-history",
        action="store_true",
        help=(
            "Replay all earlier validation seeds before the target seed "
            "to reproduce sequential evaluation history."
        ),
    )

    args = parser.parse_args()

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    validation_start, validation_count = metadata["splits"]["validation"]

    if not validation_start <= args.seed < validation_start + validation_count:
        parser.error(
            f"Seed must be a validation seed from {validation_start} through "
            f"{validation_start + validation_count - 1}"
        )

    checkpoint = run / "checkpoints" / f"{args.checkpoint}.zip"

    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    #from metadrive import MetaDriveEnv
    from agent_a_env import AgentAMetaDriveEnv
    from metadrive.examples import expert
    from stable_baselines3 import PPO

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    # Preserve the original one-seed diagnostic behavior unless replay is
    # explicitly requested. Replay mode keeps the full validation split
    # configured so earlier validation seeds can be stepped sequentially.
    if args.replay_validation_history:
        config.update(use_render=False)
    else:
        config.update(
            use_render=False,
            start_seed=args.seed,
            num_scenarios=1,
        )

    output_suffix = "_replay" if args.replay_validation_history else ""

    output_dir = (
        run
        / "diagnostics"
        / f"{args.checkpoint}_seed{args.seed}{output_suffix}"
    )

    # ------------------------------------------------------------------
    # AGENT A
    # ------------------------------------------------------------------
    #agent_env = MetaDriveEnv(config)
    agent_env =AgentAMetaDriveEnv(config)
    try:
        validate_spaces(agent_env)

        model = PPO.load(
            str(checkpoint),
            env=agent_env,
            device="cpu",
        )

        def agent_action(obs):
            return model.predict(obs, deterministic=True)[0]

        if args.replay_validation_history:
            print("\nAgent A environment:", flush=True)

            replay_validation_history(
                env=agent_env,
                action_function=agent_action,
                start_seed=validation_start,
                target_seed=args.seed,
                horizon=config["horizon"],
            )

        run_controller(
            env=agent_env,
            controller_name="agent_a",
            action_function=agent_action,
            seed=args.seed,
            horizon=config["horizon"],
            output_csv=output_dir / "agent_a.csv",
        )

    finally:
        agent_env.close()

    # ------------------------------------------------------------------
    # METADRIVE EXPERT
    # ------------------------------------------------------------------
    #expert_env = MetaDriveEnv(config)
    expert_env = AgentAMetaDriveEnv(config)
    try:
        validate_spaces(expert_env)

        # Important: when replay is enabled, use Agent A for the prior seeds
        # here too. That gives both target environments the same preceding
        # policy/environment history; only the TARGET controller differs.
        if args.replay_validation_history:
            print("\nExpert comparison environment:", flush=True)

            replay_validation_history(
                env=expert_env,
                action_function=agent_action,
                start_seed=validation_start,
                target_seed=args.seed,
                horizon=config["horizon"],
            )

        def expert_action(_obs):
            return expert(expert_env.agent)

        run_controller(
            env=expert_env,
            controller_name="expert",
            action_function=expert_action,
            seed=args.seed,
            horizon=config["horizon"],
            output_csv=output_dir / "expert.csv",
        )

    finally:
        expert_env.close()

    print("\nDiagnostic complete.")

    if args.replay_validation_history:
        print("Sequential validation history replay: ENABLED")
    else:
        print("Sequential validation history replay: DISABLED")

    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
