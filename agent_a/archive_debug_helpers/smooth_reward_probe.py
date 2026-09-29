"""Offline calibration probe for proposed Agent A smooth-driving rewards.

This script DOES NOT run MetaDrive and DOES NOT train anything.

It reads the existing failure-analysis telemetry from the four final
white-fix Agent A models and estimates the magnitude of candidate:

    1. lane-centering penalty
    2. heading-alignment penalty

The goal is to calibrate sensible reward weights before modifying training.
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

# --------------------------------------------------------------
# NORMALIZATION
# --------------------------------------------------------------

# Lateral:
#   0.0 = lane center
#   1.0 = approximately lane boundary
#
# We square the normalized value so small errors remain cheap while
# large errors near the lane boundary become increasingly expensive.

# Heading:
#   15 degrees is currently ONLY a normalization scale.
#   It is not a final reward parameter.
HEADING_SCALE_DEG = 15.0
HEADING_SCALE_RAD = math.radians(HEADING_SCALE_DEG)


# --------------------------------------------------------------
# CANDIDATE WEIGHTS
#
# These are probes only. They are NOT training settings yet.
# --------------------------------------------------------------

CANDIDATES = [
    {
        "name": "gentle",
        "lane_weight": 0.05,
        "heading_weight": 0.025,
    },
    {
        "name": "moderate",
        "lane_weight": 0.10,
        "heading_weight": 0.05,
    },
    {
        "name": "stronger",
        "lane_weight": 0.25,
        "heading_weight": 0.10,
    },
]


def read_csv(path):
    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as handle:
        return list(csv.DictReader(handle))


def as_float(value):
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
            f"No completed failure analysis found in {root}"
        )

    return max(
        candidates,
        key=lambda path: path.name,
    )


def reward_components(row):
    lateral_m = as_float(
        row[
            "reference_lateral_pre_action_m"
        ]
    )

    lane_width_m = as_float(
        row[
            "reference_lane_width_pre_action_m"
        ]
    )

    heading_rad = as_float(
        row[
            "reference_heading_error_pre_action_rad"
        ]
    )

    # ----------------------------------------------------------
    # LANE COMPONENT
    #
    # abs(lateral) / half-lane-width:
    #
    # 0.0 = centered
    # 1.0 = approximately at lane boundary
    #
    # Clip before squaring so a rare extreme value cannot
    # completely dominate the reward.
    # ----------------------------------------------------------

    lane_component = np.nan

    if (
        np.isfinite(lateral_m)
        and np.isfinite(lane_width_m)
        and lane_width_m > 1e-9
    ):
        normalized_lateral = (
            abs(lateral_m)
            / (lane_width_m / 2.0)
        )

        normalized_lateral = float(
            np.clip(
                normalized_lateral,
                0.0,
                1.0,
            )
        )

        lane_component = (
            normalized_lateral ** 2
        )

    # ----------------------------------------------------------
    # HEADING COMPONENT
    #
    # 0 deg  -> 0
    # 7.5 deg -> 0.25
    # 15 deg -> 1
    #
    # Again, clip before squaring.
    # ----------------------------------------------------------

    heading_component = np.nan

    if np.isfinite(heading_rad):
        normalized_heading = (
            abs(heading_rad)
            / HEADING_SCALE_RAD
        )

        normalized_heading = float(
            np.clip(
                normalized_heading,
                0.0,
                1.0,
            )
        )

        heading_component = (
            normalized_heading ** 2
        )

    return (
        lane_component,
        heading_component,
    )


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
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def summarize_candidate(rows, candidate):
    lane_weight = candidate[
        "lane_weight"
    ]

    heading_weight = candidate[
        "heading_weight"
    ]

    penalties = []

    for row in rows:
        lane = row[
            "lane_component"
        ]

        heading = row[
            "heading_component"
        ]

        if not (
            np.isfinite(lane)
            and np.isfinite(heading)
        ):
            continue

        penalty = (
            lane_weight * lane
            + heading_weight * heading
        )

        penalties.append(
            penalty
        )

    rewards = [
        abs(row["base_reward"])
        for row in rows
        if np.isfinite(
            row["base_reward"]
        )
    ]

    mean_penalty = mean(
        penalties
    )

    mean_abs_reward = mean(
        rewards
    )

    return {
        "candidate": candidate["name"],
        "lane_weight": lane_weight,
        "heading_weight": heading_weight,
        "steps": len(penalties),

        "mean_lane_component": mean(
            [
                row["lane_component"]
                for row in rows
            ]
        ),

        "p95_lane_component": percentile(
            [
                row["lane_component"]
                for row in rows
            ],
            95,
        ),

        "mean_heading_component": mean(
            [
                row["heading_component"]
                for row in rows
            ]
        ),

        "p95_heading_component": percentile(
            [
                row["heading_component"]
                for row in rows
            ],
            95,
        ),

        "mean_base_reward": mean(
            [
                row["base_reward"]
                for row in rows
            ]
        ),

        "mean_abs_base_reward": (
            mean_abs_reward
        ),

        "mean_candidate_penalty": (
            mean_penalty
        ),

        "p95_candidate_penalty": percentile(
            penalties,
            95,
        ),

        "max_candidate_penalty": (
            max(penalties)
            if penalties
            else np.nan
        ),

        "mean_penalty_vs_abs_reward_pct": (
            100.0
            * mean_penalty
            / mean_abs_reward
            if (
                np.isfinite(mean_penalty)
                and np.isfinite(
                    mean_abs_reward
                )
                and mean_abs_reward > 1e-12
            )
            else np.nan
        ),
    }


def main():
    step_rows = []

    for training_seed, run_name in enumerate(
        RUNS
    ):
        run_dir = (
            RESULTS
            / run_name
        )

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

        episode_summary = read_csv(
            analysis_dir
            / "episode_summary.csv"
        )

        outcome_by_seed = {
            int(row["scenario_seed"]): {
                "success": as_bool(
                    row["success"]
                ),
                "crash_vehicle": as_bool(
                    row["crash_vehicle"]
                ),
                "out_of_road": as_bool(
                    row["out_of_road"]
                ),
            }
            for row in episode_summary
        }

        for row in telemetry:
            scenario_seed = int(
                row["scenario_seed"]
            )

            lane_component, heading_component = (
                reward_components(row)
            )

            outcome = outcome_by_seed[
                scenario_seed
            ]

            step_rows.append(
                {
                    "training_seed": (
                        training_seed
                    ),
                    "run": run_name,
                    "scenario_seed": (
                        scenario_seed
                    ),
                    "step": int(
                        row["step"]
                    ),

                    "success": outcome[
                        "success"
                    ],
                    "crash_vehicle": outcome[
                        "crash_vehicle"
                    ],
                    "out_of_road": outcome[
                        "out_of_road"
                    ],

                    "base_reward": as_float(
                        row["reward"]
                    ),

                    "lateral_error_m": as_float(
                        row[
                            "reference_lateral_pre_action_m"
                        ]
                    ),

                    "lane_width_m": as_float(
                        row[
                            "reference_lane_width_pre_action_m"
                        ]
                    ),

                    "heading_error_deg": (
                        math.degrees(
                            as_float(
                                row[
                                    "reference_heading_error_pre_action_rad"
                                ]
                            )
                        )
                    ),

                    "lane_component": (
                        lane_component
                    ),

                    "heading_component": (
                        heading_component
                    ),
                }
            )

    valid_rows = [
        row
        for row in step_rows
        if (
            np.isfinite(
                row["lane_component"]
            )
            and np.isfinite(
                row["heading_component"]
            )
            and np.isfinite(
                row["base_reward"]
            )
        )
    ]

    success_rows = [
        row
        for row in valid_rows
        if row["success"]
    ]

    failure_rows = [
        row
        for row in valid_rows
        if not row["success"]
    ]

    collision_rows = [
        row
        for row in valid_rows
        if row["crash_vehicle"]
    ]

    groups = {
        "all": valid_rows,
        "successful": success_rows,
        "failed": failure_rows,
        "vehicle_collision": collision_rows,
    }

    summary_rows = []

    for group_name, rows in groups.items():
        for candidate in CANDIDATES:
            result = summarize_candidate(
                rows,
                candidate,
            )

            result = {
                "group": group_name,
                **result,
            }

            summary_rows.append(
                result
            )

    output_steps = (
        RESULTS
        / "whitefix_smooth_reward_probe_steps_s0_s3.csv"
    )

    output_summary = (
        RESULTS
        / "whitefix_smooth_reward_probe_summary_s0_s3.csv"
    )

    write_csv(
        output_steps,
        step_rows,
    )

    write_csv(
        output_summary,
        summary_rows,
    )

    print()
    print(
        "===== SMOOTH REWARD CALIBRATION ====="
    )

    print(
        f"Heading normalization scale: "
        f"{HEADING_SCALE_DEG:.1f} deg"
    )

    print()
    print(
        "Candidate | LaneW | HeadW | "
        "MeanPenalty | P95Penalty | "
        "% of |base reward|"
    )

    print("-" * 82)

    # Print the all-episode population first.
    for row in summary_rows:
        if row["group"] != "all":
            continue

        print(
            f"{row['candidate']:<9} | "
            f"{row['lane_weight']:>5.3f} | "
            f"{row['heading_weight']:>5.3f} | "
            f"{row['mean_candidate_penalty']:>11.4f} | "
            f"{row['p95_candidate_penalty']:>10.4f} | "
            f"{row['mean_penalty_vs_abs_reward_pct']:>8.2f}%"
        )

    print()
    print(
        "===== RAW COMPONENT SIZE ====="
    )

    all_candidate = next(
        row
        for row in summary_rows
        if (
            row["group"] == "all"
            and row["candidate"] == "moderate"
        )
    )

    print(
        f"Mean lane component: "
        f"{all_candidate['mean_lane_component']:.4f}"
    )

    print(
        f"P95 lane component:  "
        f"{all_candidate['p95_lane_component']:.4f}"
    )

    print(
        f"Mean heading component: "
        f"{all_candidate['mean_heading_component']:.4f}"
    )

    print(
        f"P95 heading component:  "
        f"{all_candidate['p95_heading_component']:.4f}"
    )

    print(
        f"Mean base reward/step: "
        f"{all_candidate['mean_base_reward']:.4f}"
    )

    print(
        f"Mean |base reward|/step: "
        f"{all_candidate['mean_abs_base_reward']:.4f}"
    )

    print()
    print("Saved:")
    print(output_steps)
    print(output_summary)


if __name__ == "__main__":
    main()