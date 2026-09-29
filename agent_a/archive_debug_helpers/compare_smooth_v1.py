import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "agent_a"

RUNS = {
    "clean": "a_whitefix_clean_500k_s4",
    "smooth": "a_whitefix_smooth_v1_500k_s4",
}


def latest_analysis(run_name):
    root = RESULTS / run_name / "failure_analysis"

    dirs = [
        p for p in root.glob("final_*")
        if (
            (p / "step_telemetry.csv").is_file()
            and (p / "episode_summary.csv").is_file()
        )
    ]

    if not dirs:
        raise FileNotFoundError(
            f"No failure analysis found for {run_name}"
        )

    return max(dirs, key=lambda p: p.name)


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def b(value):
    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def summarize_steps(rows):
    lat = np.asarray([
        abs(f(r["reference_lateral_pre_action_m"]))
        for r in rows
        if np.isfinite(
            f(r["reference_lateral_pre_action_m"])
        )
    ])

    heading = np.asarray([
        abs(np.degrees(
            f(r["reference_heading_error_pre_action_rad"])
        ))
        for r in rows
        if np.isfinite(
            f(r["reference_heading_error_pre_action_rad"])
        )
    ])

    return {
        "mean_lat": float(np.mean(lat)),
        "p95_lat": float(np.percentile(lat, 95)),
        "mean_heading": float(np.mean(heading)),
        "p95_heading": float(np.percentile(heading, 95)),
    }


for label, run_name in RUNS.items():
    analysis = latest_analysis(run_name)

    print(f"\n===== {label.upper()} =====")
    print(f"Using: {analysis.name}")

    steps = read_csv(
        analysis / "step_telemetry.csv"
    )

    episodes = read_csv(
        analysis / "episode_summary.csv"
    )

    overall = summarize_steps(steps)

    successes = {
        int(r["scenario_seed"])
        for r in episodes
        if b(r["success"])
    }

    offroads = {
        int(r["scenario_seed"])
        for r in episodes
        if b(r["out_of_road"])
    }

    success_steps = [
        r for r in steps
        if int(r["scenario_seed"]) in successes
    ]

    offroad_steps = [
        r for r in steps
        if int(r["scenario_seed"]) in offroads
    ]

    success_stats = (
        summarize_steps(success_steps)
        if success_steps else None
    )

    offroad_stats = (
        summarize_steps(offroad_steps)
        if offroad_steps else None
    )

    print(
        f"Overall: "
        f"mean lat={overall['mean_lat']:.3f} m | "
        f"P95 lat={overall['p95_lat']:.3f} m | "
        f"mean heading={overall['mean_heading']:.2f} deg | "
        f"P95 heading={overall['p95_heading']:.2f} deg"
    )

    if success_stats:
        print(
            f"Success: "
            f"mean lat={success_stats['mean_lat']:.3f} m | "
            f"P95 lat={success_stats['p95_lat']:.3f} m | "
            f"mean heading={success_stats['mean_heading']:.2f} deg | "
            f"P95 heading={success_stats['p95_heading']:.2f} deg"
        )

    if offroad_stats:
        print(
            f"Offroad: "
            f"mean lat={offroad_stats['mean_lat']:.3f} m | "
            f"P95 lat={offroad_stats['p95_lat']:.3f} m | "
            f"mean heading={offroad_stats['mean_heading']:.2f} deg | "
            f"P95 heading={offroad_stats['p95_heading']:.2f} deg"
        )

    recent_change_episodes = 0
    distance_values = []
    step_values = []

    for ep in episodes:
        if not b(ep["out_of_road"]):
            continue

        steps_since = f(
            ep["steps_since_last_reference_change"]
        )

        dist_since = f(
            ep["distance_since_last_reference_change_m"]
        )

        if np.isfinite(steps_since):
            step_values.append(steps_since)

        if np.isfinite(dist_since):
            distance_values.append(dist_since)

        if (
            np.isfinite(steps_since)
            and steps_since <= 20
        ):
            recent_change_episodes += 1

    print(
        f"Offroad episodes: {len(offroads)}"
    )

    if offroads:
        print(
            f"Offroad within <=20 steps of ref change: "
            f"{recent_change_episodes}/{len(offroads)} "
            f"({100.0 * recent_change_episodes / len(offroads):.1f}%)"
        )

    if step_values:
        print(
            f"Median steps since last ref change at termination: "
            f"{np.median(step_values):.1f}"
        )

    if distance_values:
        print(
            f"Median distance since last ref change: "
            f"{np.median(distance_values):.2f} m"
        )