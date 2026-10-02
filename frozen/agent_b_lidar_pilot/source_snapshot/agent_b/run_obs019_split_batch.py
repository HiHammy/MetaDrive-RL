"""Full Agent B 0:19 split diagnostic across B10/B20 seeds 0..4."""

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

CONDITIONS = ("ego_only", "nav_only", "zero_all")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_one(root, python_exe, condition, family, seed, run_name, log_dir):
    log = log_dir / f"{family}_s{seed}_{condition}.log"
    cmd = [
        str(python_exe),
        str(root / "agent_b" / "evaluate_obs019_split.py"),
        "--run", run_name,
        "--condition", condition,
        "--episodes", "50",
    ]

    with log.open("w", encoding="utf-8") as h:
        p = subprocess.run(
            cmd, cwd=root, stdout=h, stderr=subprocess.STDOUT, text=True
        )

    if p.returncode != 0:
        raise RuntimeError(
            f"{family} seed {seed} {condition} failed; see {log}"
        )

    txt = log.read_text(encoding="utf-8", errors="replace")
    saved = None
    for line in reversed(txt.splitlines()):
        if line.startswith("Validation saved: "):
            saved = Path(line.split("Validation saved: ", 1)[1].strip())
            break

    if saved is None:
        raise RuntimeError(
            f"{family} seed {seed} {condition}: output path not found"
        )

    summary = read_json(saved / "summary.json")

    # Keep episode-level rows for matched scenario analysis later.
    episode_rows = []
    with (saved / "episodes.csv").open(newline="", encoding="utf-8") as h:
        for row in csv.DictReader(h):
            row = dict(row)
            row["Family"] = family
            row["TrainingSeed"] = seed
            row["Condition"] = condition
            row["ModelRun"] = run_name
            episode_rows.append(row)

    result = {
        "Family": family,
        "TrainingSeed": seed,
        "ModelRun": run_name,
        "Condition": condition,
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

    return result, episode_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    root = Path.cwd()
    python_exe = root / ".venv" / "Scripts" / "python.exe"
    if not python_exe.is_file():
        raise RuntimeError(f"Missing venv Python: {python_exe}")

    # Preflight all 10 frozen models.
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
    out = root / "parallel_logs" / f"obs019_split_diagnostic_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    print("OBSERVATION 0:19 SPLIT DIAGNOSTIC PREFLIGHT PASS")
    print("Conditions:")
    print("  ego_only : keep 0:9, zero 9:275")
    print("  nav_only : keep 9:19, zero 0:9 and 19:275")
    print("  zero_all : zero 0:275")
    print("Models per condition: 10")
    print("Episodes/model: 50")
    print("Total full evaluations: 30")
    print("Total episodes: 1500")
    print(f"Workers: {args.workers}")
    print(f"Output: {out}\n")

    results = []
    all_episode_rows = []
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}

        for condition in CONDITIONS:
            for family, runs in RUNS.items():
                for seed, run_name in enumerate(runs):
                    f = pool.submit(
                        run_one,
                        root,
                        python_exe,
                        condition,
                        family,
                        seed,
                        run_name,
                        out,
                    )
                    futures[f] = (condition, family, seed)

        for f in as_completed(futures):
            condition, family, seed = futures[f]
            try:
                result, episode_rows = f.result()
                results.append(result)
                all_episode_rows.extend(episode_rows)

                print(
                    f"PASS {condition:9s} | {family} seed {seed} | "
                    f"success={result['DestinationSuccess']:.1%} | "
                    f"collision={result['VehicleCollision']:.1%} | "
                    f"offroad={result['OffRoad']:.1%} | "
                    f"route={result['RouteCompletion']:.1%}",
                    flush=True,
                )
            except Exception as exc:
                failures.append({
                    "Condition": condition,
                    "Family": family,
                    "TrainingSeed": seed,
                    "Error": str(exc),
                })
                print(
                    f"FAIL {condition} | {family} seed {seed} | {exc}",
                    flush=True,
                )

    if failures:
        write_csv(out / "failures.csv", failures)
        raise RuntimeError(
            f"{len(failures)} evaluations failed; see failures.csv"
        )

    results.sort(
        key=lambda r: (r["Condition"], r["Family"], r["TrainingSeed"])
    )
    write_csv(out / "obs019_split_seed_results.csv", results)

    # Preserve per-scenario episode outcomes for matched-scenario analysis.
    if all_episode_rows:
        all_episode_rows.sort(
            key=lambda r: (
                r["Condition"],
                r["Family"],
                int(r["TrainingSeed"]),
            )
        )
        write_csv(out / "obs019_split_episode_results.csv", all_episode_rows)

    means = []
    for condition in CONDITIONS:
        for family in ("B10", "B20"):
            group = [
                r for r in results
                if r["Condition"] == condition and r["Family"] == family
            ]

            def avg(key):
                return sum(float(r[key]) for r in group) / len(group)

            means.append({
                "Condition": condition,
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

    write_csv(out / "obs019_split_five_seed_means.csv", means)

    print("\n============================================")
    print("OBSERVATION 0:19 SPLIT DIAGNOSTIC COMPLETE")
    print("============================================")

    for condition in CONDITIONS:
        print(f"\n{condition}")
        for m in [x for x in means if x["Condition"] == condition]:
            print(
                f"  {m['Family']} | "
                f"success={m['MeanDestinationSuccess']:.1%} | "
                f"collision={m['MeanVehicleCollision']:.1%} | "
                f"offroad={m['MeanOffRoad']:.1%} | "
                f"route={m['MeanRouteCompletion']:.1%}"
            )

    print(f"\nSeed results: {out / 'obs019_split_seed_results.csv'}")
    print(f"Episode results: {out / 'obs019_split_episode_results.csv'}")
    print(f"Five-seed means: {out / 'obs019_split_five_seed_means.csv'}")


if __name__ == "__main__":
    main()
