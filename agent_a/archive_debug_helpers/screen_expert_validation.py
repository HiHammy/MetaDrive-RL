import argparse
import csv
import json
from pathlib import Path

from agent_a_config import (
    environment_config,
    run_path,
    validate_spaces,
)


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


def safe_lane_index(vehicle):
    lane = getattr(vehicle, "lane", None)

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

    values = []

    for lane in lanes:
        try:
            values.append(str(lane.index))
        except Exception:
            values.append(str(lane))

    return "|".join(values)


def lateral_position(vehicle):
    lane = getattr(vehicle, "lane", None)

    if lane is None:
        return float("nan")

    try:
        _, lateral = lane.local_coordinates(vehicle.position)
        return float(lateral)
    except Exception:
        return float("nan")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        required=True,
        help="Agent A run whose saved environment configuration should be used.",
    )

    args = parser.parse_args()

    run = run_path(args.run)

    metadata = json.loads(
        (run / "run.json").read_text(encoding="utf-8")
    )

    validation_start, validation_count = (
        metadata["splits"]["validation"]
    )

    from metadrive import MetaDriveEnv
    from metadrive.examples import expert

    config = environment_config(
        "validation",
        metadata["env_overrides"],
        metadata["splits"],
    )

    config.update(use_render=False)

    output_dir = run / "diagnostics" / "expert_validation_screen"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_csv = output_dir / "expert_validation_screen.csv"

    env = MetaDriveEnv(config)

    rows = []

    try:
        validate_spaces(env)

        for seed in range(
            validation_start,
            validation_start + validation_count,
        ):
            obs, _ = env.reset(seed=seed)

            total_reward = 0.0
            final_info = None
            terminated = False
            truncated = False

            for step in range(1, int(config["horizon"]) + 1):
                action = expert(env.agent)

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                total_reward += float(reward)
                final_info = info

                if terminated or truncated:
                    break

            if final_info is None:
                raise RuntimeError(
                    f"Seed {seed}: no environment steps collected."
                )

            vehicle = env.agent

            position = getattr(vehicle, "position", None)

            if position is not None and len(position) >= 2:
                world_x = float(position[0])
                world_y = float(position[1])
            else:
                world_x = float("nan")
                world_y = float("nan")

            row = {
                "scenario_seed": seed,
                "success": bool(
                    final_info.get("arrive_dest", False)
                ),
                "crash_vehicle": bool(
                    final_info.get("crash_vehicle", False)
                ),
                "crash_object": bool(
                    final_info.get("crash_object", False)
                ),
                "crash_building": bool(
                    final_info.get("crash_building", False)
                ),
                "crash_human": bool(
                    final_info.get("crash_human", False)
                ),
                "crash_sidewalk": bool(
                    final_info.get("crash_sidewalk", False)
                ),
                "out_of_road": bool(
                    final_info.get("out_of_road", False)
                ),
                "route_completion": float(
                    final_info.get(
                        "route_completion",
                        float("nan"),
                    )
                ),
                "episode_steps": step,
                "episode_reward": total_reward,
                "speed_kmh": float(
                    getattr(vehicle, "speed_km_h", float("nan"))
                ),
                "lateral_position": lateral_position(vehicle),
                "lane": safe_lane_index(vehicle),
                "reference_lanes": reference_lane_indices(vehicle),
                "world_x": world_x,
                "world_y": world_y,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_reason": termination_reason(
                    final_info,
                    terminated,
                    truncated,
                ),
            }

            rows.append(row)

            status = (
                "SUCCESS"
                if row["success"]
                else "FAIL"
            )

            print(
                f"Seed {seed}: "
                f"{status:<7} | "
                f"route={row['route_completion']:.3%} | "
                f"steps={row['episode_steps']:>4} | "
                f"reason={row['termination_reason']}",
                flush=True,
            )

    finally:
        env.close()

    with output_csv.open(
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

    failures = [
        row
        for row in rows
        if not row["success"]
    ]

    print()
    print("=" * 90)
    print("EXPERT VALIDATION SCREEN SUMMARY")
    print("=" * 90)
    print(f"Total seeds:     {len(rows)}")
    print(
        f"Expert success:  "
        f"{len(rows) - len(failures)}/{len(rows)} "
        f"({100.0 * (len(rows) - len(failures)) / len(rows):.1f}%)"
    )
    print(f"Expert failures: {len(failures)}")

    if failures:
        print()
        print("FAILED SEEDS")
        print("-" * 90)

        for row in failures:
            print(
                f"{row['scenario_seed']} | "
                f"route={row['route_completion']:.3%} | "
                f"reason={row['termination_reason']} | "
                f"lane={row['lane']} | "
                f"lat={row['lateral_position']:.3f} | "
                f"pos=({row['world_x']:.2f}, {row['world_y']:.2f})"
            )

    print()
    print(f"Saved: {output_csv}")
    print()
    print(
        "NOTE: This is a population SCREEN using sequential expert "
        "control. Confirm suspicious seeds with diagnose_seed.py "
        "--replay-validation-history before labeling them anomalous."
    )


if __name__ == "__main__":
    main()