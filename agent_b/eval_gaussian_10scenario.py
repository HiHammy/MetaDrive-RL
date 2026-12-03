r"""Evaluation-only, matched-seed Gaussian LiDAR pilot for frozen MetaDrive PPO A/B.

Run from project root: .\.venv\Scripts\python.exe .\agent_b\eval_gaussian_pilot.py

First reproduces two archived 30%-lane-dropout episodes for each frozen agent
at sigma=0, then tests valid-return-only Gaussian noise at 2.5 and 5 meters.
No model training and no writes to frozen/ or existing evaluation folders.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
from stable_baselines3 import PPO

from agent_b.agent_b_config import episode as run_episode
from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_b.lidar_gaussian_valid_returns import LidarGaussianValidReturns

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = tuple(range(1000, 1010))
SIGMAS_M = (0.0, 2.5, 5.0, 10.0)
LANE_FRACTION = 0.30
LANE_SEED_BASE = 2_000_033
LIDAR_SEED_BASE = 3_000_033

A_RUN = ROOT / "frozen/agent_a_v1/runs/a_whitefix_clean_2m_s0"
B_RUN = ROOT / "frozen/agent_b_lane12_v1/runs/b_lane12_burst3_p30_2m_s0"
A_REF_GLOB = (
    "lane12_encoding_pilot_a_whitefix_clean_2m_s0_"
    "lane12_p030_b3_m0p5_*/episodes.csv"
)
B_REF_GLOB = "final_lane12_p030_b3_m0p5_20261001T190207_665952Z/episodes.csv"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load frozen module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_reference(pattern_root: Path, pattern: str):
    files = list(pattern_root.glob(pattern))
    if len(files) != 1:
        raise RuntimeError(f"Expected one reference, found {len(files)} for {pattern_root / pattern}")
    with files[0].open(encoding="utf-8", newline="") as handle:
        rows = {int(row["scenario_seed"]): row for row in csv.DictReader(handle)}
    if not all(seed in rows for seed in SCENARIOS):
        raise RuntimeError(f"Reference missing scenario seeds: {files[0]}")
    return rows, files[0]


def assert_reference(actual: dict, expected: dict, mask_count: int, agent_name: str):
    seed = actual["scenario_seed"]
    bool_keys = ("success", "crash_vehicle", "out_of_road")
    for key in bool_keys:
        expected_bool = expected[key].strip().lower() == "true"
        if bool(actual[key]) != expected_bool:
            raise AssertionError(
                f"ZERO-NOISE PARITY FAILURE {agent_name} scenario {seed}: "
                f"{key} actual={actual[key]} expected={expected_bool}"
            )
    if int(actual["episode_length"]) != int(expected["episode_length"]):
        raise AssertionError(f"ZERO-NOISE PARITY FAILURE: {agent_name} scenario {seed}: episode_length")
    for key in ("route_completion", "episode_reward"):
        if not np.isclose(float(actual[key]), float(expected[key]), rtol=0, atol=1e-5):
            raise AssertionError(
                f"ZERO-NOISE PARITY FAILURE {agent_name} scenario {seed}: "
                f"{key} actual={actual[key]} expected={expected[key]}"
            )
    if mask_count != int(expected["masked_decisions"]):
        raise AssertionError(
            f"ZERO-NOISE PARITY FAILURE {agent_name} scenario {seed}: "
            f"masked={mask_count} expected={expected['masked_decisions']}"
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    # Guard against accidental edits to the active, previously audited B environment.
    for name in ("agent_b_config.py", "agent_b_env.py", "lane_state_dropout.py"):
        active = ROOT / "agent_b" / name
        frozen = ROOT / "frozen/agent_b_lane12_v1/active_refined_source" / name
        if active.read_bytes() != frozen.read_bytes():
            raise RuntimeError(f"Refusing non-frozen Agent B source: {name}")

    a_meta = json.loads((A_RUN / "run.json").read_text(encoding="utf-8"))
    b_meta = json.loads((B_RUN / "run.json").read_text(encoding="utf-8"))
    if (a_meta["splits"]["validation"] != [1000, 50] or
            b_meta["splits"]["validation"] != [1000, 50]):
        raise RuntimeError("Validation split differs from frozen protocol")
    if any(2000 <= seed <= 2099 for seed in SCENARIOS):
        raise RuntimeError("Reserved final-test seeds are prohibited")

    a_source = A_RUN / "source"
    a_cfg = load_module(a_source / "agent_a_config.py", "frozen_agent_a_cfg_gaussian_pilot")
    a_env_module = load_module(a_source / "agent_a_env.py", "frozen_agent_a_env_gaussian_pilot")
    a_cfg_data = a_cfg.environment_config(
        "validation", base=a_meta["env_overrides"], splits=a_meta["splits"]
    )
    b_cfg_data = dict(b_meta["env_overrides"])
    b_cfg_data.update(start_seed=1000, num_scenarios=50)

    if a_cfg_data != b_cfg_data:
        raise RuntimeError("Agent A/B frozen environment configurations differ; no comparison run")

    a_ref, a_ref_path = read_reference(
        ROOT / "results/agent_b/lane_state_a_eval", A_REF_GLOB
    )
    b_ref, b_ref_path = read_reference(
        ROOT / "results/agent_b/b_lane12_burst3_p30_2m_s0/evaluation_lane_state", B_REF_GLOB
    )

    agents = (
        ("A", A_RUN / "final.zip", a_env_module.AgentAMetaDriveEnv, a_cfg_data, a_ref),
        ("B", B_RUN / "final.zip", AgentBMetaDriveEnv, b_cfg_data, b_ref),
    )
    for _, checkpoint, _, _, _ in agents:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    output_base = ROOT / "results/agent_b/gaussian_valid_return_pilot"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = output_base / f"matched_a_b_s0_10scenarios_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), out / "eval_gaussian_10scenario.py")
    for fname in ("lidar_gaussian_noise.py", "lidar_gaussian_valid_returns.py", "lane_state_dropout.py"):
        shutil.copy2(ROOT / "agent_b" / fname, out / fname)

    record = {
        "status": "started",
        "description": "Frozen A vs refined B, validation-only, paired lane dropout 30%, valid-return LiDAR Gaussian noise",
        "sigma_m_levels": SIGMAS_M,
        "scenario_seeds": SCENARIOS,
        "mask_indices": [1, 2],
        "mask_value": 0.5,
        "mask_target_decision_fraction": LANE_FRACTION,
        "burst_length": 3,
        "lane_dropout_seed_rule": "2000033 + scenario_seed",
        "lidar_noise_seed_rule": "3000033 + scenario_seed",
        "policy": "deterministic PPO",
        "model_sha256": {agent: sha256(path) for agent, path, _, _, _ in agents},
        "source_references": {"A": str(a_ref_path), "B": str(b_ref_path)},
        "same_frozen_environment_config": True,
        "reserved_test_scenarios_used": False,
    }
    (out / "protocol.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    rows = []
    result_csv = out / "episodes.csv"
    print(f"Results folder: {out}", flush=True)

    try:
        with result_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = None
            for sigma in SIGMAS_M:
                for agent_name, checkpoint, env_class, cfg_data, reference in agents:
                    model = PPO.load(str(checkpoint), device="cpu")
                    lane = LaneStateBurstDropout(
                        env_class(cfg_data), target_fraction=LANE_FRACTION,
                        burst_length=3, rng_seed=LANE_SEED_BASE, mask_value=0.5,
                    )
                    env = LidarGaussianValidReturns(
                        lane, sigma_m=sigma, lidar_distance_m=50.0,
                        rng_seed=LIDAR_SEED_BASE,
                    )
                    try:
                        if env.observation_space.shape != (275,) or env.action_space.shape != (2,):
                            raise RuntimeError("Unexpected policy observation/action space")
                        predict = lambda obs: model.predict(obs, deterministic=True)[0]
                        for seed in SCENARIOS:
                            lane.rng = np.random.default_rng(LANE_SEED_BASE + seed)
                            lane.rng_seed = LANE_SEED_BASE + seed
                            env.set_rng_seed(LIDAR_SEED_BASE + seed)
                            before_l = lane.statistics()
                            before_n = env.statistics()
                            actual = run_episode(env, predict, seed, cfg_data["horizon"])
                            after_l = lane.statistics()
                            after_n = env.statistics()
                            masked = after_l["actual_masked_decisions"] - before_l["actual_masked_decisions"]
                            observed = after_l["actual_policy_decisions"] - before_l["actual_policy_decisions"]
                            noisy_scans = after_n["actual_noisy_decisions"] - before_n["actual_noisy_decisions"]
                            valid_beams = after_n["valid_return_values"] - before_n["valid_return_values"]
                            clipped = after_n["clipped_lidar_values"] - before_n["clipped_lidar_values"]

                            if sigma == 0.0:
                                assert_reference(actual, reference[seed], masked, agent_name)
                                print(f"PASS: {agent_name} seed {seed} reproduces original 30% dropout at sigma=0", flush=True)
                            row = dict(actual)
                            row.update({
                                "agent": agent_name,
                                "training_seed": 0,
                                "sigma_m": sigma,
                                "lane_masked_decisions": masked,
                                "policy_observations": observed,
                                "lidar_noisy_scans": noisy_scans,
                                "lidar_valid_returns": valid_beams,
                                "lidar_clipped_valid_returns": clipped,
                            })
                            if writer is None:
                                writer = csv.DictWriter(handle, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            handle.flush()
                            rows.append(row)
                            print(
                                f"{agent_name} sigma={sigma:g}m seed={seed}: "
                                f"success={actual['success']} route={actual['route_completion']:.1%} "
                                f"offroad={actual['out_of_road']} valid_returns={valid_beams} "
                                f"clipped_valid={clipped}", flush=True,
                            )
                    finally:
                        env.close()
        record["status"] = "complete"
        record["episodes_completed"] = len(rows)
        (out / "protocol.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("\n=== PILOT SUMMARY (10 scenarios per condition; exploratory) ===")
        for sigma in SIGMAS_M:
            for name in ("A", "B"):
                subset = [r for r in rows if r["sigma_m"] == sigma and r["agent"] == name]
                print(f"{name} sigma={sigma:g}m: successes={sum(r['success'] for r in subset)}/{len(subset)}, "
                      f"mean route={np.mean([r['route_completion'] for r in subset]):.1%}")
        print(f"\nPILOT COMPLETE. Upload: {result_csv}")
        print(f"Also upload: {out / 'protocol.json'}")
    except BaseException:
        print(f"Pilot incomplete; partial records retained in: {out}", flush=True)
        raise


if __name__ == "__main__":
    main()
