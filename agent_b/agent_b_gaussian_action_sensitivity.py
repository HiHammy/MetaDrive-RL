r"""Evaluation-only Gaussian LiDAR *action-sensitivity* diagnostic.

Run from MetaDriveRL root:
    .\.venv\Scripts\python.exe -m agent_b.agent_b_gaussian_action_sensitivity

For frozen Agent A / B (training seed 0), replay clean-policy trajectories
with the SAME 30% paired lane-state dropout as the frozen validation
comparison. At every real policy decision, perturb ONLY valid LiDAR returns
using the already-tested LidarGaussianValidReturns implementation, and
compare actions predicted for the exact same state/observation.

CRUCIAL: Always EXECUTE THE CLEAN POLICY'S ACTION. Noisy predictions are
counterfactual, never executed. This isolates immediate policy sensitivity
from altered future trajectories; this is NOT a noisy-policy success test.

No retraining, no reserved-test seeds, no checkpoint modification. Writes only
new, timestamped results under results/agent_b/gaussian_action_sensitivity/.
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

from agent_b.agent_b_config import EVENTS
from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_b.lidar_gaussian_valid_returns import LidarGaussianValidReturns

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = tuple(range(1000, 1010))
SIGMAS_M = (2.5, 5.0, 10.0)
LANE_FRACTION = 0.30
LANE_SEED_BASE = 2_000_033
LIDAR_SEED_BASE = 3_000_033

A_RUN = ROOT / "frozen/agent_a_v1/runs/a_whitefix_clean_2m_s0"
B_RUN = ROOT / "frozen/agent_b_lane12_v1/runs/b_lane12_burst3_p30_2m_s0"
A_REF_PATTERN = (
    "lane12_encoding_pilot_a_whitefix_clean_2m_s0_"
    "lane12_p030_b3_m0p5_*/episodes.csv"
)
B_REF_PATTERN = "final_lane12_p030_b3_m0p5_20261001T190207_665952Z/episodes.csv"
CSV_FIELDS = (
    "agent", "training_seed", "scenario_seed", "decision_index", "sigma_m",
    "lane_state_masked", "valid_lidar_returns", "clipped_valid_returns",
    "clean_steer", "clean_longitudinal", "noisy_steer", "noisy_longitudinal",
    "abs_steer_delta", "abs_longitudinal_delta", "action_l2_delta",
)


def load_frozen_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference(root: Path, pattern: str):
    matches = list(root.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected ONE archived reference at {root / pattern}, got {len(matches)}")
    with matches[0].open(encoding="utf-8", newline="") as handle:
        reference = {int(row["scenario_seed"]): row for row in csv.DictReader(handle)}
    missing = set(SCENARIOS) - set(reference)
    if missing:
        raise RuntimeError(f"Archived reference missing scenarios: {sorted(missing)}")
    return reference, matches[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_baseline(result: dict, archived: dict, agent: str):
    seed = result["scenario_seed"]
    for key in ("success", "crash_vehicle", "out_of_road"):
        expected = archived[key].strip().lower() == "true"
        if bool(result[key]) != expected:
            raise AssertionError(f"{agent} {seed}: baseline {key}: {result[key]} vs {expected}")
    for key in ("episode_length", "masked_decisions"):
        if int(result[key]) != int(archived[key]):
            raise AssertionError(f"{agent} {seed}: baseline {key}: {result[key]} vs {archived[key]}")
    for key in ("route_completion", "episode_reward"):
        if not np.isclose(float(result[key]), float(archived[key]), rtol=0, atol=1e-5):
            raise AssertionError(f"{agent} {seed}: baseline {key}: {result[key]} vs {archived[key]}")


def action_vector(model: PPO, observation: np.ndarray) -> np.ndarray:
    action, _ = model.predict(observation, deterministic=True)
    result = np.asarray(action).reshape(-1)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise RuntimeError(f"Unexpected or invalid PPO action: {result}")
    return result


def run_clean_trajectory(agent: str, model: PPO, env, noises: dict,
                         seed: int, horizon: int, writer, action_data: list):
    lane = env
    lane.rng_seed = LANE_SEED_BASE + seed
    lane.rng = np.random.default_rng(lane.rng_seed)

    for sigma, noise in noises.items():
        noise.set_rng_seed(LIDAR_SEED_BASE + seed)

    before_mask = lane.masked_decisions
    obs, _ = lane.reset(seed=seed)
    masked_this_obs = lane.masked_decisions - before_mask
    assert masked_this_obs in (0, 1)

    accumulated_reward = 0.0
    masked_total = 0
    flags = {event: False for event in EVENTS}

    for decision in range(1, horizon + 1):
        obs = np.asarray(obs)
        if obs.shape != (275,):
            raise RuntimeError(f"Invalid policy observation shape {obs.shape}")
        clean_action = action_vector(model, obs)
        masked_total += masked_this_obs
        valid = obs[35:275] < 1.0
        n_valid = int(np.count_nonzero(valid))

        for sigma, noise in noises.items():
            old_clipped = noise.clipped_lidar_values
            # Call the same tested transformation used by reset()/step(), but
            # do NOT step through its wrapper: the environment will execute
            # only the original clean action, so paths remain identical.
            noisy_obs = noise._corrupt_policy_observation(obs)
            noisy_obs = np.asarray(noisy_obs)
            if not np.array_equal(noisy_obs[:35], obs[:35]):
                raise AssertionError("Non-LiDAR observations changed")
            if not np.array_equal(noisy_obs[35:275][~valid], obs[35:275][~valid]):
                raise AssertionError("No-return beams changed")
            if not np.all(np.isfinite(noisy_obs[35:275])) or np.any(noisy_obs[35:275] < 0) or np.any(noisy_obs[35:275] > 1):
                raise AssertionError("Noisy LiDAR outside permitted range")

            noisy_action = action_vector(model, noisy_obs)
            if n_valid == 0 and not np.array_equal(noisy_action, clean_action):
                raise AssertionError("Action changed despite identical observations")
            absolute_delta = np.abs(noisy_action - clean_action)
            row = {
                "agent": agent, "training_seed": 0, "scenario_seed": seed,
                "decision_index": decision, "sigma_m": sigma,
                "lane_state_masked": int(masked_this_obs),
                "valid_lidar_returns": n_valid,
                "clipped_valid_returns": noise.clipped_lidar_values - old_clipped,
                "clean_steer": clean_action[0], "clean_longitudinal": clean_action[1],
                "noisy_steer": noisy_action[0], "noisy_longitudinal": noisy_action[1],
                "abs_steer_delta": absolute_delta[0],
                "abs_longitudinal_delta": absolute_delta[1],
                "action_l2_delta": float(np.linalg.norm(absolute_delta)),
            }
            writer.writerow(row)
            action_data.append(row)

        # Noisy actions are counterfactual; ONLY the clean action is executed.
        previous_masked = lane.masked_decisions
        obs, reward, terminated, truncated, info = lane.step(clean_action)
        accumulated_reward += float(reward)
        for event in EVENTS:
            flags[event] |= bool(info.get(event, False))

        if terminated or truncated:
            if "route_completion" not in info:
                raise RuntimeError(f"{agent} {seed}: missing route_completion")
            return {
                "agent": agent,
                "scenario_seed": seed,
                "success": bool(info.get("arrive_dest", False)),
                "crash_vehicle": flags["crash_vehicle"],
                "out_of_road": flags["out_of_road"],
                "route_completion": float(info["route_completion"]),
                "episode_reward": accumulated_reward,
                "episode_length": decision,
                "masked_decisions": masked_total,
            }

        masked_this_obs = lane.masked_decisions - previous_masked
        assert masked_this_obs in (0, 1)

    raise RuntimeError(f"{agent} {seed}: episode failed to end at horizon {horizon}")


def summarize_actions(rows):
    print("\n=== POLICY ACTION SENSITIVITY: CLEAN vs NOISY ON SAME OBSERVATION ===")
    print("All comparisons are counterfactual; noise-perturbed actions WERE NOT executed.")
    for agent in ("A", "B"):
        for sigma in SIGMAS_M:
            group = [row for row in rows if row["agent"] == agent and row["sigma_m"] == sigma]
            if not group:
                raise RuntimeError("Missing sensitivity results")
            steer = np.array([row["abs_steer_delta"] for row in group])
            lon = np.array([row["abs_longitudinal_delta"] for row in group])
            valid = np.array([row["valid_lidar_returns"] > 0 for row in group])
            masked = np.array([row["lane_state_masked"] == 1 for row in group])
            changed = np.maximum(steer, lon) > 0.05
            print(
                f"{agent} sigma={sigma:g}m: decisions={len(group)}, "
                f"with-returns={valid.mean():.1%}, "
                f"mean|steer delta|={steer.mean():.5f}, "
                f"p95|steer delta|={np.percentile(steer, 95):.5f}, "
                f"mean|longitudinal delta|={lon.mean():.5f}, "
                f"any-action-delta>0.05={changed.mean():.1%}, "
                f"masked={masked.mean():.1%}", flush=True
            )
            for name, subset in (("lane_masked", masked), ("lane_unmasked", ~masked)):
                if subset.any():
                    print(
                        f"    {name}: n={subset.sum()}, "
                        f"any-action-delta>0.05={changed[subset].mean():.1%}, "
                        f"mean|steer delta|={steer[subset].mean():.5f}"
                    )


def main():
    for name in ("agent_b_config.py", "agent_b_env.py", "lane_state_dropout.py"):
        active = ROOT / "agent_b" / name
        frozen = ROOT / "frozen/agent_b_lane12_v1/active_refined_source" / name
        if active.read_bytes() != frozen.read_bytes():
            raise RuntimeError(f"Refusing to run on modified original source: {name}")

    a_meta = json.loads((A_RUN / "run.json").read_text(encoding="utf-8"))
    b_meta = json.loads((B_RUN / "run.json").read_text(encoding="utf-8"))
    if a_meta["splits"]["validation"] != [1000, 50] or b_meta["splits"]["validation"] != [1000, 50]:
        raise RuntimeError("Frozen validation split changed")
    if any(not (1000 <= seed <= 1049) for seed in SCENARIOS):
        raise RuntimeError("Only original validation scenarios may be used")

    a_cfg_module = load_frozen_module(
        A_RUN / "source/agent_a_config.py", "frozen_agent_a_cfg_action_sensitivity"
    )
    a_env_module = load_frozen_module(
        A_RUN / "source/agent_a_env.py", "frozen_agent_a_env_action_sensitivity"
    )
    a_cfg = a_cfg_module.environment_config(
        "validation", base=a_meta["env_overrides"], splits=a_meta["splits"]
    )
    b_cfg = dict(b_meta["env_overrides"])
    b_cfg.update(start_seed=1000, num_scenarios=50)
    if a_cfg != b_cfg:
        raise RuntimeError("Frozen Agent A/B environment configs are not identical")

    a_ref, a_ref_file = load_reference(ROOT / "results/agent_b/lane_state_a_eval", A_REF_PATTERN)
    b_ref, b_ref_file = load_reference(
        ROOT / "results/agent_b/b_lane12_burst3_p30_2m_s0/evaluation_lane_state", B_REF_PATTERN
    )
    agents = (
        ("A", A_RUN / "final.zip", a_env_module.AgentAMetaDriveEnv, a_cfg, a_ref),
        ("B", B_RUN / "final.zip", AgentBMetaDriveEnv, b_cfg, b_ref),
    )
    for _, checkpoint, _, _, _ in agents:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    output_base = ROOT / "results/agent_b/gaussian_action_sensitivity"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = output_base / f"frozen_A_B_s0_10scenarios_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    for fname in (
        "agent_b_gaussian_action_sensitivity.py", "lidar_gaussian_noise.py",
        "lidar_gaussian_valid_returns.py", "lane_state_dropout.py",
    ):
        shutil.copy2(ROOT / "agent_b" / fname, output_dir / fname)

    protocol = {
        "status": "started",
        "purpose": "Instantaneous counterfactual PPO action response to valid-return LiDAR Gaussian noise",
        "NOT_outcome_evaluation": True,
        "executed_policy": "frozen deterministic PPO on clean LiDAR with paired lane-state dropout",
        "counterfactual_policy": "same PPO and same observation, valid-return-only LiDAR Gaussian noise",
        "sigma_m_levels": SIGMAS_M,
        "scenario_seeds": SCENARIOS,
        "training_seed": 0,
        "lane_mask_indices": [1, 2],
        "lane_mask_value": 0.5,
        "lane_dropout_fraction": LANE_FRACTION,
        "lane_burst_length": 3,
        "lane_seed_rule": "2000033 + scenario_seed",
        "lidar_seed_rule": "3000033 + scenario_seed, separately for each sigma",
        "model_sha256": {name: sha256(model_file) for name, model_file, *_ in agents},
        "source_references": {"A": str(a_ref_file), "B": str(b_ref_file)},
        "matched_frozen_environment": True,
        "reserved_test_seeds_used": False,
    }
    protocol_path = output_dir / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    action_data = []
    episode_data = []
    print("Results folder:", output_dir, flush=True)
    try:
        with (output_dir / "paired_actions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for agent, checkpoint, env_type, cfg, reference in agents:
                model = PPO.load(str(checkpoint), device="cpu")
                lane = LaneStateBurstDropout(
                    env_type(cfg), target_fraction=LANE_FRACTION, burst_length=3,
                    rng_seed=LANE_SEED_BASE, mask_value=0.5,
                )
                # The wrappers below are transformation-only: they all share
                # the SAME clean environment but are never reset() or step()ed.
                # Only lane.reset()/lane.step(clean_action) control the simulator.
                noises = {
                    sigma: LidarGaussianValidReturns(
                        lane, sigma_m=sigma, lidar_distance_m=50.0,
                        rng_seed=LIDAR_SEED_BASE,
                    )
                    for sigma in SIGMAS_M
                }
                try:
                    if lane.observation_space.shape != (275,) or lane.action_space.shape != (2,):
                        raise RuntimeError("Invalid frozen policy observation/action shape")
                    for seed in SCENARIOS:
                        result = run_clean_trajectory(
                            agent, model, lane, noises, seed, cfg["horizon"], writer, action_data
                        )
                        compare_baseline(result, reference[seed], agent)
                        episode_data.append(result)
                        handle.flush()
                        print(
                            f"PASS baseline {agent} scenario {seed}: "
                            f"steps={result['episode_length']} "
                            f"success={result['success']} "
                            f"route={result['route_completion']:.2%}", flush=True
                        )
                finally:
                    lane.close()

        with (output_dir / "clean_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(episode_data[0]))
            writer.writeheader()
            writer.writerows(episode_data)
        summarize_actions(action_data)
        protocol.update(
            status="complete",
            clean_episodes_completed=len(episode_data),
            paired_action_observations=len(action_data),
            files=["paired_actions.csv", "clean_episodes.csv", "protocol.json"],
        )
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        print("\nACTION-SENSITIVITY DIAGNOSTIC COMPLETE", flush=True)
        print("Upload:", output_dir / "paired_actions.csv", flush=True)
        print("Upload:", output_dir / "protocol.json", flush=True)
    except BaseException:
        print(f"INCOMPLETE: partial diagnostic saved at {output_dir}", flush=True)
        raise


if __name__ == "__main__":
    main()
