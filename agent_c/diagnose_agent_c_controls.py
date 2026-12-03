"""Read-only, matched-scenario Agent C steering/throttle diagnostic.

Usage from C:\\Projects\\MetaDriveRL:
    .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_agent_c_controls

Compares existing seed-0 checkpoints from the original 10-epoch run
and the 3-epoch diagnostic. Never trains, writes checkpoints, or touches
reserved test scenarios. Results go in a new timestamped diagnostics folder.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import RESULTS, SPLITS, environment_config

SCENARIOS = tuple(range(1000, 1010))  # First 10 held-out validation scenarios; never test.
DROPOUT_SEED_BASE = 2_000_033
MODELS = (
    ("D1_3epoch_614K", "c_diag_epochs3_614400_s0", "agent_c_614400_steps"),
    ("C_10epoch_614K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_614400_steps"),
    ("C_10epoch_1434K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_1433600_steps"),
    ("C_10epoch_final", "c_lane12_lstm64_burst3_p30_2m_s0", "final"),
)
EVENTS = ("crash_vehicle", "crash_object", "crash_building", "crash_human", "crash_sidewalk")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def recurrent_actor_hidden_norm(state) -> float:
    """Record memory magnitude for sanity checking, not as an RL quality metric."""
    actor = state.pi if hasattr(state, "pi") else state[0]
    return float(np.linalg.norm(np.asarray(actor[0])))


def run_episode(env, model, scenario, model_name):
    dropout_seed = DROPOUT_SEED_BASE + scenario
    env.rng = np.random.default_rng(dropout_seed)
    env.rng_seed = dropout_seed
    old_stats = env.statistics()
    obs, _ = env.reset(seed=scenario)
    state = None
    episode_start = np.array([True], dtype=bool)
    decisions = []
    final_info = None
    episode_reward = 0.0
    collision = False
    offroad = False
    horizon = environment_config("validation")["horizon"]

    for index in range(1, horizon + 1):
        # Values are policy-visible observations. Indices 1 and 2 may be masked.
        lane_distance_obs = float(obs[1])
        heading_error_obs = float(obs[2])
        action, state = model.predict(
            obs, state=state, episode_start=episode_start, deterministic=True
        )
        action = np.asarray(action).reshape(-1)  # Preserve inference output dtype in env.step.
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError(f"Invalid action {model_name} scenario {scenario}: {action}")
        decisions.append({
            "model": model_name,
            "scenario": scenario,
            "decision": index,
            "policy_obs_lane_boundary": lane_distance_obs,
            "policy_obs_heading_error": heading_error_obs,
            "steer": float(action[0]),
            "longitudinal": float(action[1]),
            "actor_hidden_norm": recurrent_actor_hidden_norm(state),
        })
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += float(reward)
        collision |= any(bool(info.get(key, False)) for key in EVENTS)
        offroad |= bool(info.get("out_of_road", False))
        episode_start[0] = False
        if terminated or truncated:
            final_info = info
            break

    if final_info is None:
        raise RuntimeError(f"Episode exceeded horizon for {model_name} scenario {scenario}")
    new_stats = env.statistics()
    policy_steps = new_stats["actual_policy_decisions"] - old_stats["actual_policy_decisions"]
    masked = new_stats["actual_masked_decisions"] - old_stats["actual_masked_decisions"]
    if policy_steps != len(decisions):
        raise RuntimeError(f"Dropout accounting mismatch for {model_name} scenario {scenario}")
    steering = np.array([r["steer"] for r in decisions])
    longitudinal = np.array([r["longitudinal"] for r in decisions])
    norms = np.array([r["actor_hidden_norm"] for r in decisions])
    first = min(20, len(decisions))
    episode = {
        "model": model_name,
        "scenario": scenario,
        "success": int(bool(final_info.get("arrive_dest", False))),
        "route_completion": float(final_info["route_completion"]),
        "offroad": int(offroad),
        "any_collision": int(collision),
        "steps": len(decisions),
        "reward": episode_reward,
        "masked_fraction": masked / policy_steps,
        "mean_steer": float(steering.mean()),
        "mean_abs_steer": float(np.abs(steering).mean()),
        "steer_over_08_fraction": float((np.abs(steering) > 0.8).mean()),
        "steer_positive_fraction": float((steering > 0.1).mean()),
        "steer_negative_fraction": float((steering < -0.1).mean()),
        "mean_longitudinal": float(longitudinal.mean()),
        "longitudinal_over_08_fraction": float((longitudinal > 0.8).mean()),
        "longitudinal_under_neg02_fraction": float((longitudinal < -0.2).mean()),
        "early_20_mean_steer": float(steering[:first].mean()),
        "early_20_mean_longitudinal": float(longitudinal[:first].mean()),
        "early_20_mean_abs_steer": float(np.abs(steering[:first]).mean()),
        "actor_hidden_norm_first": float(norms[0]),
        "actor_hidden_norm_last": float(norms[-1]),
    }
    return decisions, episode


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    val_start, val_n = SPLITS["validation"]
    test_start, test_n = SPLITS["test_reserved"]
    assert all(val_start <= s < val_start + val_n for s in SCENARIOS)
    assert all(not (test_start <= s < test_start + test_n) for s in SCENARIOS)
    all_decisions, all_episodes, fingerprints = [], [], {}

    for label, run_name, checkpoint_name in MODELS:
        run_dir = RESULTS / run_name
        meta_path = run_dir / "run.json"
        path = run_dir / "checkpoints" / f"{checkpoint_name}.zip"
        if not meta_path.is_file() or not path.is_file():
            raise FileNotFoundError(f"Required files missing for {label}: {path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") != "complete" or meta.get("training_seed") != 0:
            raise RuntimeError(f"Unexpected incomplete/wrong-seed checkpoint: {path}")
        if meta.get("lane_state_dropout", {}).get("indices") != [1, 2]:
            raise RuntimeError(f"Wrong original training dropout: {path}")
        fingerprints[label] = {"checkpoint": str(path), "sha256": digest(path)}
        model = RecurrentPPO.load(str(path), device="cpu")
        if model.policy.observation_space.shape != (275,) or model.policy.action_space.shape != (2,):
            raise RuntimeError(f"Unexpected model shape: {label}")

        env = LaneStateBurstDropout(
            AgentBMetaDriveEnv(environment_config("validation")),
            target_fraction=0.30, burst_length=3,
            rng_seed=DROPOUT_SEED_BASE, mask_value=0.5,
        )
        print(f"\n{label}: {len(SCENARIOS)} validation scenarios", flush=True)
        subset = []
        try:
            for scenario in SCENARIOS:
                actions, episode = run_episode(env, model, scenario, label)
                all_decisions.extend(actions)
                all_episodes.append(episode)
                subset.append(episode)
                print(
                    f"  {scenario}: steps={episode['steps']} "
                    f"route={episode['route_completion']:.1%} "
                    f"offroad={episode['offroad']} "
                    f"steer(first20)={episode['early_20_mean_steer']:+.3f} "
                    f"long(first20)={episode['early_20_mean_longitudinal']:+.3f}",
                    flush=True,
                )
        finally:
            env.close()
        mean = lambda key: float(np.mean([r[key] for r in subset]))
        print(
            f"  SUMMARY {label}: success={mean('success'):.0%} "
            f"route={mean('route_completion'):.1%} offroad={mean('offroad'):.0%} "
            f"steer_abs={mean('mean_abs_steer'):.3f} "
            f"steer_saturated={mean('steer_over_08_fraction'):.1%} "
            f"longitudinal={mean('mean_longitudinal'):+.3f} "
            f"full_throttle={mean('longitudinal_over_08_fraction'):.1%}",
            flush=True,
        )

    out_dir = RESULTS / "diagnostics" / (
        "control_actions_val10_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "decisions.csv", all_decisions)
    write_csv(out_dir / "episodes.csv", all_episodes)
    (out_dir / "manifest.json").write_text(json.dumps({
        "purpose": "Action-behavior comparison, not unbiased checkpoint selection",
        "scenarios": list(SCENARIOS),
        "dropout_fraction": 0.3,
        "dropout_burst": 3,
        "dropout_mask_value": 0.5,
        "dropout_seed_base": DROPOUT_SEED_BASE,
        "deterministic": True,
        "memory": "initialized fresh for every scenario, carried across decisions",
        "checkpoints": fingerprints,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nACTION DIAGNOSTIC COMPLETE", flush=True)
    print(f"Episodes CSV: {out_dir / 'episodes.csv'}", flush=True)
    print(f"Decisions CSV: {out_dir / 'decisions.csv'}", flush=True)
    print(f"Results: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
