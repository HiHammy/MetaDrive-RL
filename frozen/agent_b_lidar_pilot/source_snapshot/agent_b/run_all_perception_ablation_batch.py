"""Run all-perception ablation on frozen B10/B20 seeds 0..4."""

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


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_one(root, python_exe, condition, seed, run_name, log_dir):
    log = log_dir / f"{condition}_s{seed}.log"
    cmd = [
        str(python_exe),
        str(root / "agent_b" / "evaluate_all_perception_ablation.py"),
        "--run", run_name,
        "--episodes", "50",
    ]
    with log.open("w", encoding="utf-8") as h:
        p = subprocess.run(
            cmd, cwd=root, stdout=h, stderr=subprocess.STDOUT, text=True
        )

    if p.returncode != 0:
        raise RuntimeError(f"{condition} seed {seed} failed; see {log}")

    txt = log.read_text(encoding="utf-8", errors="replace")
    saved = None
    for line in reversed(txt.splitlines()):
        if line.startswith("Validation saved: "):
            saved = Path(line.split("Validation saved: ", 1)[1].strip())
            break
    if saved is None:
        raise RuntimeError(f"{condition} seed {seed}: output path not found")

    summary = read_json(saved / "summary.json")
    return {
        "Condition": condition,
        "TrainingSeed": seed,
        "ModelRun": run_name,
        "Ablation": "all_perception_19_275_zero",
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

    # Preflight: all 10 trained models complete; validation remains 1000..1049.
    for condition, runs in RUNS.items():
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
    out = root / "parallel_logs" / f"allperception19_275_ablation_{stamp}"
    out.mkdir(parents=True, exist_ok=False)

    print("FULL ALL-PERCEPTION ABLATION PREFLIGHT PASS")
    print("Mask: 19:275 = 0 | only 0:19 ego/navigation preserved")
    print("Models: 10 | episodes/model: 50 | total episodes: 500")
    print(f"Workers: {args.workers}")
    print(f"Output: {out}\n")

    rows = []
    failures = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for condition, runs in RUNS.items():
            for seed, run_name in enumerate(runs):
                f = pool.submit(
                    run_one, root, python_exe,
                    condition, seed, run_name, out
                )
                futures[f] = (condition, seed)

        for f in as_completed(futures):
            condition, seed = futures[f]
            try:
                row = f.result()
                rows.append(row)
                print(
                    f"PASS {condition} seed {seed} | "
                    f"success={row['DestinationSuccess']:.1%} | "
                    f"offroad={row['OffRoad']:.1%} | "
                    f"route={row['RouteCompletion']:.1%}",
                    flush=True,
                )
            except Exception as exc:
                failures.append({
                    "Condition": condition,
                    "TrainingSeed": seed,
                    "Error": str(exc),
                })
                print(
                    f"FAIL {condition} seed {seed} | {exc}",
                    flush=True,
                )

    if failures:
        write_csv(out / "failures.csv", failures)
        raise RuntimeError(
            f"{len(failures)} evaluations failed; see failures.csv"
        )

    rows.sort(key=lambda r: (r["Condition"], r["TrainingSeed"]))
    write_csv(out / "allperception19_275_seed_results.csv", rows)

    means = []
    for condition in ("B10", "B20"):
        group = [r for r in rows if r["Condition"] == condition]

        def avg(key):
            return sum(float(r[key]) for r in group) / len(group)

        means.append({
            "Condition": condition,
            "Ablation": "all_perception_19_275_zero",
            "MeanDestinationSuccess": avg("DestinationSuccess"),
            "MeanVehicleCollision": avg("VehicleCollision"),
            "MeanAnyCollision": avg("AnyCollision"),
            "MeanOffRoad": avg("OffRoad"),
            "MeanRouteCompletion": avg("RouteCompletion"),
            "MeanReward": avg("MeanReward"),
            "MeanEpisodeLength": avg("MeanEpisodeLength"),
            "Seeds": len(group),
        })

    write_csv(out / "allperception19_275_five_seed_means.csv", means)

    print("\n============================================")
    print("ALL-PERCEPTION ABLATION COMPLETE")
    print("============================================")
    for m in means:
        print(
            f"{m['Condition']} | "
            f"success={m['MeanDestinationSuccess']:.1%} | "
            f"offroad={m['MeanOffRoad']:.1%} | "
            f"route={m['MeanRouteCompletion']:.1%}"
        )

    print(f"\nSeed results: {out / 'allperception19_275_seed_results.csv'}")
    print(f"Five-seed means: {out / 'allperception19_275_five_seed_means.csv'}")


if __name__ == "__main__":
    main()
