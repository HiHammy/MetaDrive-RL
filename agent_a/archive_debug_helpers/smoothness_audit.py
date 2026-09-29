"""Quantify steering/lane smoothness from existing Agent A telemetry.

This script DOES NOT run MetaDrive and DOES NOT retrain anything.
It reads the latest completed failure-analysis telemetry for the
final white-fix Agent A models and measures driving quality.

Primary questions:
- How far from the reference-lane center does Agent A drive?
- How misaligned is it with the reference lane?
- How large are its steering commands?
- How abruptly does steering change?
- How often does it make large left/right reversals?
"""

import csv
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results" / "agent_a"

RUNS = [
    "a_whitefix_clean_2m_s0",
    "a_whitefix_clean_2m_s1",
    "a_whitefix_clean_2m_s2",
    "a_whitefix_clean_2m_s3",
]

# These thresholds are diagnostic only.
# They DO NOT change training or define a reward yet.
LARGE_STEERING_THRESHOLD = 0.50
LARGE_STEERING_CHANGE_THRESHOLD = 0.40
REVERSAL_STEERING_THRESHOLD = 0.25


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    if value is None or value == "":
        return np.nan

    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def as_bool(value):
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def latest_failure_analysis(run_dir):
    root = run_dir / "failure_analysis"

    candidates = [
        path
        for path in root.glob("final_*")
        if (
            (path / "step_telemetry.csv").is_file()
            and (path / "episode_summary.csv").is_file()
        )
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No completed failure-analysis output found in {root}"
        )

    return max(
        candidates,
        key=lambda path: path.name,
    )


def percentile(values, q):
    values = np.asarray(
        [
            value
            for value in values
            if np.isfinite(value)
        ],
        dtype=float,
    )

    if values.size == 0:
        return np.nan

    return float(np.percentile(values, q))


def mean(values):
    values = np.asarray(
        [
            value
            for value in values
            if np.isfinite(value)
        ],
        dtype=float,
    )

    if values.size == 0:
        return np.nan

    return float(np.mean(values))


def fraction(flags):
    flags = list(flags)

    if not flags:
        return np.nan

    return float(
        np.mean(
            np.asarray(
                flags,
                dtype=float,
            )
        )
    )


def analyze_episode(rows):
    steering = np.asarray(
        [
            as_float(row["action_steering"])
            for row in rows
        ],
        dtype=float,
    )

    lateral = np.asarray(
        [
            as_float(
                row[
                    "reference_lateral_pre_action_m"
                ]
            )
            for row in rows
        ],
        dtype=float,
    )

    heading = np.asarray(
        [
            as_float(
                row[
                    "reference_heading_error_pre_action_rad"
                ]
            )
            for row in rows
        ],
        dtype=float,
    )

    lane_width = np.asarray(
        [
            as_float(
                row[
                    "reference_lane_width_pre_action_m"
                ]
            )
            for row in rows
        ],
        dtype=float,
    )

    speed = np.asarray(
        [
            as_float(
                row["speed_kmh_pre_action"]
            )
            for row in rows
        ],
        dtype=float,
    )

    # --------------------------------------------------------------
    # STEERING CHANGE
    # --------------------------------------------------------------
    steering_change = np.abs(
        np.diff(steering)
    )

    # A "hard reversal" means:
    # - steering changes sign
    # - both consecutive commands are meaningfully large
    hard_reversals = []

    for previous, current in zip(
        steering[:-1],
        steering[1:],
    ):
        hard_reversals.append(
            (
                previous * current < 0.0
                and abs(previous)
                >= REVERSAL_STEERING_THRESHOLD
                and abs(current)
                >= REVERSAL_STEERING_THRESHOLD
            )
        )

    # --------------------------------------------------------------
    # NORMALIZED LATERAL ERROR
    #
    # 0.0 = centered
    # 1.0 = approximately at a lane boundary
    # --------------------------------------------------------------
    half_width = lane_width / 2.0

    valid_width = (
        np.isfinite(half_width)
        & (half_width > 1e-9)
    )

    normalized_lateral = np.full(
        lateral.shape,
        np.nan,
        dtype=float,
    )

    normalized_lateral[valid_width] = (
        np.abs(lateral[valid_width])
        / half_width[valid_width]
    )

    return {
        "steps": len(rows),

        "mean_speed_kmh": mean(speed),

        "mean_abs_lateral_m": mean(
            np.abs(lateral)
        ),
        "p95_abs_lateral_m": percentile(
            np.abs(lateral),
            95,
        ),

        "mean_normalized_lateral": mean(
            normalized_lateral
        ),
        "p95_normalized_lateral": percentile(
            normalized_lateral,
            95,
        ),

        "mean_abs_heading_deg": mean(
            np.degrees(
                np.abs(heading)
            )
        ),
        "p95_abs_heading_deg": percentile(
            np.degrees(
                np.abs(heading)
            ),
            95,
        ),

        "mean_abs_steering": mean(
            np.abs(steering)
        ),
        "p95_abs_steering": percentile(
            np.abs(steering),
            95,
        ),

        "large_steering_fraction": fraction(
            np.abs(steering)
            >= LARGE_STEERING_THRESHOLD
        ),

        "mean_abs_steering_change": mean(
            steering_change
        ),
        "p95_abs_steering_change": percentile(
            steering_change,
            95,
        ),

        "large_steering_change_fraction": fraction(
            steering_change
            >= LARGE_STEERING_CHANGE_THRESHOLD
        ),

        "hard_reversal_count": int(
            sum(hard_reversals)
        ),
        "hard_reversal_fraction": fraction(
            hard_reversals
        ),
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


def aggregate(rows, label):
    numeric_fields = [
        "mean_speed_kmh",
        "mean_abs_lateral_m",
        "p95_abs_lateral_m",
        "mean_normalized_lateral",
        "p95_normalized_lateral",
        "mean_abs_heading_deg",
        "p95_abs_heading_deg",
        "mean_abs_steering",
        "p95_abs_steering",
        "large_steering_fraction",
        "mean_abs_steering_change",
        "p95_abs_steering_change",
        "large_steering_change_fraction",
        "hard_reversal_count",
        "hard_reversal_fraction",
    ]

    result = {
        "group": label,
        "episodes": len(rows),
    }

    for field in numeric_fields:
        result[field] = mean(
            [
                as_float(row[field])
                for row in rows
            ]
        )

    return result


def main():
    per_episode = []

    for training_seed, run_name in enumerate(RUNS):
        run_dir = RESULTS / run_name

        analysis_dir = latest_failure_analysis(
            run_dir
        )

        print(
            f"{run_name}: using "
            f"{analysis_dir.name}"
        )

        telemetry = read_csv(
            analysis_dir
            / "step_telemetry.csv"
        )

        summaries = read_csv(
            analysis_dir
            / "episode_summary.csv"
        )

        summary_by_seed = {
            int(row["scenario_seed"]): row
            for row in summaries
        }

        rows_by_seed = {}

        for row in telemetry:
            seed = int(
                row["scenario_seed"]
            )

            rows_by_seed.setdefault(
                seed,
                [],
            ).append(row)

        for scenario_seed, rows in sorted(
            rows_by_seed.items()
        ):
            summary = summary_by_seed[
                scenario_seed
            ]

            metrics = analyze_episode(
                rows
            )

            per_episode.append(
                {
                    "training_seed": training_seed,
                    "run": run_name,
                    "scenario_seed": scenario_seed,
                    "success": as_bool(
                        summary["success"]
                    ),
                    "crash_vehicle": as_bool(
                        summary[
                            "crash_vehicle"
                        ]
                    ),
                    "out_of_road": as_bool(
                        summary[
                            "out_of_road"
                        ]
                    ),
                    **metrics,
                }
            )

    # --------------------------------------------------------------
    # GROUPS
    #
    # Episode-level averaging keeps long episodes from dominating
    # the statistics simply because they contain more time steps.
    # --------------------------------------------------------------
    all_rows = per_episode

    success_rows = [
        row
        for row in per_episode
        if row["success"]
    ]

    failed_rows = [
        row
        for row in per_episode
        if not row["success"]
    ]

    collision_rows = [
        row
        for row in per_episode
        if row["crash_vehicle"]
    ]

    offroad_rows = [
        row
        for row in per_episode
        if row["out_of_road"]
    ]

    aggregate_rows = [
        aggregate(
            all_rows,
            "all_episodes",
        ),
        aggregate(
            success_rows,
            "successful_episodes",
        ),
        aggregate(
            failed_rows,
            "failed_episodes",
        ),
        aggregate(
            collision_rows,
            "vehicle_collision_episodes",
        ),
        aggregate(
            offroad_rows,
            "offroad_episodes",
        ),
    ]

    output_episode = (
        RESULTS
        / "whitefix_smoothness_per_episode_s0_s3.csv"
    )

    output_summary = (
        RESULTS
        / "whitefix_smoothness_summary_s0_s3.csv"
    )

    write_csv(
        output_episode,
        per_episode,
    )

    write_csv(
        output_summary,
        aggregate_rows,
    )

    print()
    print(
        "===== AGENT A SMOOTHNESS AUDIT ====="
    )

    print(
        "Group | Episodes | "
        "LatErr(m) | Heading(deg) | "
        "|Steer| | dSteer | HardRev/Ep"
    )

    print("-" * 100)

    for row in aggregate_rows:
        print(
            f"{row['group']:<27} | "
            f"{row['episodes']:>3} | "
            f"{row['mean_abs_lateral_m']:>9.3f} | "
            f"{row['mean_abs_heading_deg']:>12.2f} | "
            f"{row['mean_abs_steering']:>7.3f} | "
            f"{row['mean_abs_steering_change']:>6.3f} | "
            f"{row['hard_reversal_count']:>10.2f}"
        )

    print()
    print("Saved:")
    print(output_episode)
    print(output_summary)


if __name__ == "__main__":
    main()