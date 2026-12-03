"""Agent C validation-only intervention with persistent environments and reference RNG resets.

From C:\\Projects\\MetaDriveRL:
    .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_agent_c_forward_fill

Runs deterministic RecurrentPPO rollouts under the SAME 30% paired dropout
schedule per scenario, comparing original masking with causal last-observation-
carried-forward input. This is an *evaluation intervention*, not a training
change. Only previously observed values are carried forward; never reads
unmasked ground truth from a dropped timestep. Does not touch reserved test.

This version uses one persistent environment per checkpoint/mode, and explicitly
reseeds the dropout RNG per scenario BEFORE reset. That matches the frozen
Agent C evaluator and earlier action diagnostic more closely than v2, which
constructed a brand-new MetaDrive environment for every scenario.

Changes in actions can alter subsequent observations and episode lengths; the
paired comparison is by scenario seed, not identical full trajectories.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import RESULTS, SPLITS, PROJECT_ROOT, environment_config

DROPOUT_SEED_BASE = 2_000_033
CHECKPOINTS = (
    ("C_10epoch_1434K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_1433600_steps"),
    ("C_10epoch_final", "c_lane12_lstm64_burst3_p30_2m_s0", "final"),
)
MODES = ("original_mask", "carry_index1", "carry_both")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1_048_576), b""):
            h.update(block)
    return h.hexdigest()


def simulate(env, model, scenario, mode, label):
    # Match frozen Agent C evaluator: reuse environment and reseed dropout RNG
    # for every episode. Always reset recurrent state at scenario start.
    dropout_seed = DROPOUT_SEED_BASE + scenario
    env.rng = np.random.default_rng(dropout_seed)
    env.rng_seed = dropout_seed
    prior = env.masked_decisions
    obs, _ = env.reset(seed=scenario)
    masked = env.masked_decisions != prior
    state = None
    episode_start = np.array([True], dtype=bool)
    last_good = {1: None, 2: None}
    carried = 0
    initial_mask_no_history = 0
    masked_decisions = 0
    reward_total = 0.0
    flags = {k: False for k in (
        "out_of_road", "crash_vehicle", "crash_object", "crash_building",
        "crash_human", "crash_sidewalk"
    )}
    decisions = []
    horizon = int(environment_config("validation")["horizon"])
    for t in range(1, horizon + 1):
        obs = np.asarray(obs)
        policy_obs = np.array(obs, copy=True)
        if not masked:
            last_good[1] = float(obs[1])
            last_good[2] = float(obs[2])
        else:
            masked_decisions += 1
            if mode != "original_mask":
                target_indices = (1,) if mode == "carry_index1" else (1, 2)
                for idx in target_indices:
                    if last_good[idx] is not None:
                        policy_obs[idx] = last_good[idx]
                        carried += 1
                    else:
                        initial_mask_no_history += 1
        action, state = model.predict(
            policy_obs, state=state, episode_start=episode_start, deterministic=True
        )
        action = np.asarray(action).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError(f"Bad action {label} {mode} {scenario} {t}: {action}")
        decisions.append({
            "model": label, "mode": mode, "scenario": scenario,
            "decision": t, "masked": int(masked),
            "original_obs_index1": float(obs[1]),
            "supplied_obs_index1": float(policy_obs[1]),
            "original_obs_index2": float(obs[2]),
            "supplied_obs_index2": float(policy_obs[2]),
            "steer": float(action[0]), "longitudinal": float(action[1]),
        })
        prior = env.masked_decisions
        obs, reward, terminated, truncated, info = env.step(action)
        reward_total += float(reward)
        for k in flags:
            flags[k] |= bool(info.get(k, False))
        episode_start[0] = False
        if terminated or truncated:
            break
        masked = env.masked_decisions != prior
    else:
        raise RuntimeError(f"Episode exceeded horizon: {label}/{mode}/{scenario}")
    outcome = {
        "model": label, "mode": mode, "scenario": scenario,
        "success": int(bool(info.get("arrive_dest", False))),
        "route_completion": float(info["route_completion"]),
        "offroad": int(flags["out_of_road"]),
        "any_collision": int(any(flags[k] for k in flags if k.startswith("crash_"))),
        "steps": len(decisions), "reward": reward_total,
        "masked_decisions": masked_decisions,
        "mask_fraction": masked_decisions / len(decisions),
        "carried_values": carried,
        "no_prior_for_masked_value": initial_mask_no_history,
        "mean_abs_steer": float(np.mean([abs(x["steer"]) for x in decisions])),
    }
    return outcome, decisions



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10,
                        help="First N validation scenarios (default 10; max 50)")
    args = parser.parse_args()
    vstart, vcount = SPLITS["validation"]
    tstart, tcount = SPLITS["test_reserved"]
    if not 1 <= args.episodes <= min(vcount, 50):
        parser.error("--episodes must be 1..50")
    scenarios = list(range(vstart, vstart + args.episodes))
    if any(tstart <= s < tstart + tcount for s in scenarios):
        raise RuntimeError("Refusing to access reserved test scenarios")

    output = RESULTS / "diagnostics" / (
        "forward_fill_v3_val" + str(args.episodes) + "_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    meta = {
        "purpose": "Validation-only paired rollout with persistent env per mode and RNG reset per episode",
        "scenarios": scenarios, "modes": MODES,
        "dropout_fraction": 0.30, "dropout_seed_base": DROPOUT_SEED_BASE,
        "dropout_burst": 3, "dropout_mask_value": 0.5,
        "policy_action": "deterministic",
        "lstm_state": "reset per scenario, carried across decisions",
        "previous_values_only": True, "reserved_test_untouched": True,
        "harness": "persistent environment per checkpoint/mode; per-scenario dropout RNG reset",
        "checkpoints": {},
    }
    rows = []
    step_rows = []
    try:
        for label, run, ckpt_name in CHECKPOINTS:
            run_dir = RESULTS / run
            ckpt = run_dir / "checkpoints" / f"{ckpt_name}.zip"
            run_meta = run_dir / "run.json"
            if not ckpt.is_file() or not run_meta.is_file():
                raise FileNotFoundError(str(ckpt))
            train_metadata = json.loads(run_meta.read_text(encoding="utf-8"))
            if train_metadata.get("status") != "complete" or train_metadata.get("training_seed") != 0:
                raise RuntimeError(f"Unexpected run metadata: {run}")
            for name, expected in train_metadata.get("frozen_source_hashes", {}).items():
                local_file = PROJECT_ROOT / "agent_b" / name
                if sha256(local_file) != expected:
                    raise RuntimeError(f"Frozen source mismatch: {local_file}")
            model = RecurrentPPO.load(str(ckpt), device="cpu")
            if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
                raise RuntimeError(f"Model observation/action shape mismatch: {label}")
            meta["checkpoints"][label] = {"path": str(ckpt), "sha256": sha256(ckpt)}
            print(f"\n{label}", flush=True)
            for mode in MODES:
                env = LaneStateBurstDropout(
                    AgentBMetaDriveEnv(environment_config("validation")),
                    target_fraction=0.30, burst_length=3,
                    rng_seed=DROPOUT_SEED_BASE, mask_value=0.5,
                )
                sub = []
                try:
                    for scenario in scenarios:
                        outcome, decisions = simulate(env, model, scenario, mode, label)
                        sub.append(outcome)
                        rows.append(outcome)
                        step_rows.extend(decisions)
                finally:
                    env.close()
                success = np.mean([r["success"] for r in sub])
                route = np.mean([r["route_completion"] for r in sub])
                offroad = np.mean([r["offroad"] for r in sub])
                collision = np.mean([r["any_collision"] for r in sub])
                length = np.mean([r["steps"] for r in sub])
                print(f"  SUMMARY {mode:15s}: success={success:.0%} "
                      f"route={route:.1%} offroad={offroad:.0%} "
                      f"collision={collision:.0%} mean_steps={length:.1f}", flush=True)
                if args.episodes == 10 and mode == "original_mask":
                    # This is a reproducibility guard, NOT a result to optimize.
                    # Original 10-scenario control-actions diagnostic (Nov 9).
                    reference = {
                        "C_10epoch_1434K": (0.30, 0.737, 0.40),
                        "C_10epoch_final": (0.0, 0.315, 1.0),
                    }
                    exp_s, exp_r, exp_o = reference[label]
                    if (abs(success-exp_s) > 0.001 or
                        abs(route-exp_r) > 0.012 or
                        abs(offroad-exp_o) > 0.001):
                        raise RuntimeError(
                            f"Baseline mismatch for {label}: got "
                            f"success={success:.1%} route={route:.1%} "
                            f"offroad={offroad:.1%}; expected approx "
                            f"{exp_s:.1%}, {exp_r:.1%}, {exp_o:.1%}. "
                            "Do not interpret forward-fill improvements until "
                            "baseline discrepancy is resolved."
                        )
                    print("  BASELINE REPRODUCIBILITY CHECK: PASS", flush=True)
            reference = {r["scenario"]: r for r in rows if r["model"] == label and r["mode"] == "original_mask"}
            for mode in MODES[1:]:
                matched = [r for r in rows if r["model"] == label and r["mode"] == mode]
                gains = [r["route_completion"] - reference[r["scenario"]]["route_completion"] for r in matched]
                print(f"  PAIRED {mode}: mean route delta={np.mean(gains):+.1%} "
                      f"scenarios improved={sum(x > 0 for x in gains)}/{len(gains)}", flush=True)
        for filename, data in (("episodes.csv", rows), ("decisions.csv", step_rows)):
            with (output / filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    except Exception:
        (output / "manifest_incomplete.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        raise
    print("\nFORWARD-FILL DIAGNOSTIC COMPLETE", flush=True)
    print("Episodes CSV:", output / "episodes.csv", flush=True)
    print("Decisions CSV:", output / "decisions.csv", flush=True)
    print("Results:", output, flush=True)

if __name__ == "__main__":
    main()
