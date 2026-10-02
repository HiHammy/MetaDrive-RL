"""Run all nine 0:9 leave-one-out diagnostics across B10/B20 seeds."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

RUNS = {
    "B10": [f"b_lidar_burst3_p10_2m_s{i}" for i in range(5)],
    "B20": [f"b_lidar_burst3_p20_2m_s{i}" for i in range(5)],
}

FEATURE_LABELS = {
    0: "left_road_boundary_distance",
    1: "right_road_boundary_distance",
    2: "heading_error_to_reference_lane",
    3: "normalized_speed",
    4: "current_steering",
    5: "previous_action_0",
    6: "previous_action_1",
    7: "yaw_rate",
    8: "lateral_lane_position",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_one(root, python_exe, family, seed, run_name, leave_out_index, log_dir):
    label = FEATURE_LABELS[leave_out_index]
    log = log_dir / f"{family}_s{seed}_leaveout{leave_out_index}_{label}.log"

    cmd = [
        str(python_exe),
        str(root / "agent_b" / "evaluate_obs0_9_leave_one_out.py"),
        "--run", run_name,
        "--leave-out-index", str(leave_out_index),
        "--episodes", "50",
    ]

    with log.open("w", encoding="utf-8") as h:
        p = subprocess.run(
            cmd, cwd=root, stdout=h, stderr=subprocess.STDOUT, text=True
        )

    if p.returncode != 0:
        raise RuntimeError(
            f"{family} seed {seed} leave-out {leave_out_index} failed; see {log}"
        )

    txt = log.read_text(encoding="utf-8", errors="replace")
    saved = None
    for line in reversed(txt.splitlines()):
        if line.startswith("Validation saved: "):
            saved = Path(line.split("Validation saved: ", 1)[1].strip())
            break

    if saved is None:
        raise RuntimeError(
            f"{family} seed {seed} leave-out {leave_out_index}: output not found"
        )

    summary = read_json(saved / "summary.json")

    return {
        "Family": family,
        "TrainingSeed": seed,
        "ModelRun": run_name,
        "LeaveOutIndex": leave_out_index,
        "FeatureLabel": label,
        "Episodes": int(summary["episodes"]),
        "DestinationSuccess": float(summary["success_rate"]),
        "VehicleCollision": float(summary["vehicle_collision_rate"]),
        "AnyCollision": float(summary["any_collision_rate"]),
        "OffRoad": float(summary["off_road_rate"]),
        "RouteCompletion": float(summary["mean_route_completion"]),
        "MeanReward": float(summary["mean_episode_reward"]),
        "MeanEpisodeLength": float(summary["mean_episode_length"]),
        "SummaryPath": str(saved / "summary.json"),
        "LogPath": str(log),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    root = Path.cwd()
    python_exe = root / ".venv" / "Scripts" / "python.exe"
    if not python_exe.is_file():
        raise RuntimeError(f"Missing venv Python: {python_exe}")

    for family, runs in RUNS.items():
        for seed, run_name in enumerate(runs):
            run_dir = root / "results" / "agent_b" / run_name
            meta = read_json(run_dir / "run.json")
            if meta.get("status") != "complete":
                raise RuntimeError(f"{run_name}: not complete")
            if meta["splits"]["validation"] != [1000, 50]:
                raise RuntimeError(
                    f"{run_name}: unexpected validation split "
                    f"{meta['splits']['validation']}"
                )
            if not (run_dir / "checkpoints" / "final.zip").is_file():
                raise RuntimeError(f"{run_name}: missing final checkpoint")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = root / "parallel_logs" / f"obs0_9_leave_one_out_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    print("OBSERVATION 0:9 LEAVE-ONE-OUT DIAGNOSTIC PREFLIGHT PASS")
    print("Each condition keeps 8 of 9 ego/lane features.")
    print("The selected feature is zeroed; 9:275 is also zero.")
    print("9 leave-one-out cases x 10 models x 50 episodes = 4500 episodes")
    print(f"Workers: {args.workers}")
    print(f"Output: {out}\n")

    rows = []
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}

        for leave_out_index in range(9):
            for family, runs in RUNS.items():
                for seed, run_name in enumerate(runs):
                    f = pool.submit(
                        run_one,
                        root,
                        python_exe,
                        family,
                        seed,
                        run_name,
                        leave_out_index,
                        out,
                    )
                    futures[f] = (family, seed, leave_out_index)

        for f in as_completed(futures):
            family, seed, leave_out_index = futures[f]
            try:
                row = f.result()
                rows.append(row)

                print(
                    f"PASS leave {leave_out_index} | {family} seed {seed} | "
                    f"success={row['DestinationSuccess']:.1%} | "
                    f"collision={row['VehicleCollision']:.1%} | "
                    f"offroad={row['OffRoad']:.1%} | "
                    f"route={row['RouteCompletion']:.1%}",
                    flush=True,
                )

            except Exception as exc:
                failures.append({
                    "Family": family,
                    "TrainingSeed": seed,
                    "LeaveOutIndex": leave_out_index,
                    "Error": str(exc),
                })
                print(
                    f"FAIL leave {leave_out_index} | {family} seed {seed} | {exc}",
                    flush=True,
                )

    if failures:
        write_csv(out / "failures.csv", failures)
        raise RuntimeError(
            f"{len(failures)} evaluations failed; see failures.csv"
        )

    rows.sort(
        key=lambda r: (r["LeaveOutIndex"], r["Family"], r["TrainingSeed"])
    )
    write_csv(out / "obs0_9_leave_one_out_seed_results.csv", rows)

    means = []

    for leave_out_index in range(9):
        for family in ("B10", "B20"):
            group = [
                r for r in rows
                if r["LeaveOutIndex"] == leave_out_index
                and r["Family"] == family
            ]

            def avg(key):
                return sum(float(r[key]) for r in group) / len(group)

            means.append({
                "LeaveOutIndex": leave_out_index,
                "FeatureLabel": FEATURE_LABELS[leave_out_index],
                "Family": family,
                "MeanDestinationSuccess": avg("DestinationSuccess"),
                "MeanVehicleCollision": avg("VehicleCollision"),
                "MeanAnyCollision": avg("AnyCollision"),
                "MeanOffRoad": avg("OffRoad"),
                "MeanRouteCompletion": avg("RouteCompletion"),
                "MeanReward": avg("MeanReward"),
                "MeanEpisodeLength": avg("MeanEpisodeLength"),
                "Seeds": len(group),
            })

    write_csv(out / "obs0_9_leave_one_out_five_seed_means.csv", means)

    print("\n================================================")
    print("0:9 LEAVE-ONE-OUT DIAGNOSTIC COMPLETE")
    print("================================================")
    print("Reference with ALL 0:9 present:")
    print("  B10 success=50.4%")
    print("  B20 success=50.0%")

    for leave_out_index in range(9):
        print(
            f"\nRemove index {leave_out_index}: "
            f"{FEATURE_LABELS[leave_out_index]}"
        )
        for m in [x for x in means if x["LeaveOutIndex"] == leave_out_index]:
            print(
                f"  {m['Family']} | "
                f"success={m['MeanDestinationSuccess']:.1%} | "
                f"collision={m['MeanVehicleCollision']:.1%} | "
                f"offroad={m['MeanOffRoad']:.1%} | "
                f"route={m['MeanRouteCompletion']:.1%}"
            )

    print(
        f"\nSeed results: "
        f"{out / 'obs0_9_leave_one_out_seed_results.csv'}"
    )
    print(
        f"Five-seed means: "
        f"{out / 'obs0_9_leave_one_out_five_seed_means.csv'}"
    )


if __name__ == "__main__":
    main()
