"""Validation-only, matched forward-fill diagnostic for frozen Agent B (seeds 0 and 1).

Run from C:\\Projects\\MetaDriveRL:
    .\\.venv\\Scripts\\python.exe -m agent_b.diagnose_agent_b_forward_fill --episodes 50

Compare PPO (no LSTM) under the EXACT same paired lane-state dropout RNG,
validation scenarios and observation interventions previously tested on Agent C.
Each run and mode uses one persistent MetaDrive environment, with the dropout
RNG reseeded separately for every scenario; no checkpoint or training changes.

Importantly: the original-mask baseline MUST reproduce the saved frozen B
50-scenario metrics before the intervention is evaluated. If it doesn't, this
script raises an error and you should inspect the environment or configuration.

'carry_index1' means using only the most recently *observed* valid index 1
value during an outage; it NEVER reads hidden unmasked simulator data.
'carry_both' applies the same procedure to indexes 1 and 2.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout

ROOT = Path(__file__).resolve().parent.parent
B_RESULTS = ROOT / "results" / "agent_b"
OUTPUT_ROOT = ROOT / "results" / "agent_c" / "diagnostics"
DROPOUT_SEED_BASE = 2_000_033
MODES = ("original_mask", "carry_index1", "carry_both")
# Values archived from frozen Agent B evaluation on scenarios 1000-1049,
# target dropout=0.30, burst_length=3, mask_value=0.5.
FROZEN_REFERENCE = {
    0: {"success": .58, "route": .829884243392272, "offroad": .08},
    1: {"success": .56, "route": .7916424022637766, "offroad": .16},
}
SOURCE_SHA256 = {
    "agent_b_env.py": "27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b",
    "lane_state_dropout.py": "e58aae4a8d41ecc9fe7f43c434f5b7051efd86a0a04e38a7a7cbb00ddfeb1a6b",
}
FLAGS = ("out_of_road", "crash_vehicle", "crash_object",
         "crash_building", "crash_human", "crash_sidewalk")


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_metadata(seed):
    name = f"b_lane12_burst3_p30_2m_s{seed}"
    folder = B_RESULTS / name
    source = folder / "run.json"
    model_file = folder / "checkpoints" / "final.zip"
    if not source.is_file() or not model_file.is_file():
        raise FileNotFoundError(f"Missing frozen Agent B run/checkpoint: {folder}")
    meta = json.loads(source.read_text(encoding="utf-8"))
    dropout = meta.get("lane_state_dropout", {})
    if meta.get("status") != "complete" or meta.get("seed") != seed:
        raise RuntimeError(f"Incorrect training metadata: {source}")
    if (dropout.get("type") != "paired_lane_state_burst"
            or dropout.get("masked_indices") != [1, 2]
            or dropout.get("mask_value") != 0.5
            or dropout.get("burst_length_decisions") != 3
            or abs(float(dropout.get("target_decision_fraction", -1)) - 0.30) > 1e-12):
        raise RuntimeError(f"Not the frozen lane12 baseline: {source}")
    splits = meta["splits"]
    if splits.get("validation") != [1000, 50] or splits.get("test_reserved") != [2000, 100]:
        raise RuntimeError(f"Unexpected validation/test splits: {source}")
    cfg = json.loads(json.dumps(meta["env_overrides"]))
    cfg.update(start_seed=1000, num_scenarios=50)
    return name, meta, cfg, model_file


def evaluate_episode(env, model, scenario, mode, label, horizon):
    # Reuse environment across episodes, matching frozen B original evaluator.
    # Independent dropout RNG stream per scenario and per evaluation mode.
    dropout_seed = DROPOUT_SEED_BASE + scenario
    env.rng = np.random.default_rng(dropout_seed)
    env.rng_seed = dropout_seed
    previous_mask_total = env.masked_decisions
    obs, _ = env.reset(seed=scenario)
    masked = env.masked_decisions != previous_mask_total
    last_valid = {1: None, 2: None}
    flags = {key: False for key in FLAGS}
    sum_reward = 0.0
    mask_count = 0
    carry_count = 0
    no_history = 0
    step_rows = []
    for decision in range(1, horizon + 1):
        observation = np.asarray(obs)
        if observation.shape != (275,):
            raise RuntimeError(f"Unexpected observation shape {observation.shape}")
        policy_obs = np.array(observation, copy=True)
        if not masked:
            last_valid[1] = float(observation[1])
            last_valid[2] = float(observation[2])
        else:
            mask_count += 1
            indices = () if mode == "original_mask" else ((1,) if mode == "carry_index1" else (1, 2))
            for index in indices:
                if last_valid[index] is None:
                    no_history += 1
                else:
                    policy_obs[index] = last_valid[index]
                    carry_count += 1
        action, _ = model.predict(policy_obs, deterministic=True)
        action = np.asarray(action).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError(f"Invalid policy action: {label}, {scenario}, {decision}, {action}")
        step_rows.append({
            "model": label, "mode": mode, "scenario": scenario, "decision": decision,
            "masked": int(masked),
            "observation1": float(observation[1]), "policy_observation1": float(policy_obs[1]),
            "observation2": float(observation[2]), "policy_observation2": float(policy_obs[2]),
            "steering": float(action[0]), "longitudinal": float(action[1]),
        })
        before_step = env.masked_decisions
        obs, reward, terminated, truncated, info = env.step(action)
        sum_reward += float(reward)
        for key in FLAGS:
            flags[key] |= bool(info.get(key, False))
        if terminated or truncated:
            break
        masked = env.masked_decisions != before_step
    else:
        raise RuntimeError(f"Horizon exceeded: {label}, {mode}, {scenario}")
    if "route_completion" not in info:
        raise KeyError(f"Missing route completion: {label}/{mode}/{scenario}")
    outcome = {
        "model": label, "mode": mode, "scenario": scenario,
        "success": int(bool(info.get("arrive_dest", False))),
        "route_completion": float(info["route_completion"]),
        "offroad": int(flags["out_of_road"]),
        "any_collision": int(any(flags[key] for key in FLAGS if key.startswith("crash_"))),
        "steps": decision, "reward": sum_reward,
        "masked_decisions": mask_count, "masked_fraction": mask_count / decision,
        "carried_values": carry_count, "no_prior_value": no_history,
    }
    return outcome, step_rows


def summary(rows):
    def avg(field):
        return float(np.mean([r[field] for r in rows]))
    return {
        "success": avg("success"), "route": avg("route_completion"),
        "offroad": avg("offroad"), "collision": avg("any_collision"),
        "mean_steps": avg("steps"),
        "masked_fraction": sum(r["masked_decisions"] for r in rows) / sum(r["steps"] for r in rows),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50,
                        help="First N validation scenarios, 1..50; default 50")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1],
                        help="Frozen training seeds to evaluate, only 0 and 1")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 50:
        parser.error("--episodes must be in range 1..50")
    if not args.seeds or set(args.seeds) - {0, 1}:
        parser.error("--seeds may contain only 0 and/or 1")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds contains duplicates")
    for filename, expected in SOURCE_SHA256.items():
        path = ROOT / "agent_b" / filename
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Frozen source hash mismatch: {path}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = OUTPUT_ROOT / f"agent_b_forward_fill_val{args.episodes}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "Matched B forward-fill, evaluation-only, not training",
        "validation_scenarios": list(range(1000, 1000 + args.episodes)),
        "train_seeds": args.seeds, "modes": list(MODES),
        "dropout_fraction": 0.30, "mask_value": 0.5, "burst": 3,
        "dropout_seed_base": DROPOUT_SEED_BASE,
        "persistent_env_per_model_and_mode": True,
        "rng_reseed_per_scenario": True,
        "deterministic_policy": True, "reserved_test_untouched": True,
        "models": {}, "frozen_source_hashes": SOURCE_SHA256,
    }
    all_episodes, all_decisions = [], []
    try:
        for seed in args.seeds:
            run_name, meta, cfg, model_path = run_metadata(seed)
            model = PPO.load(str(model_path), device="cpu")
            if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
                raise RuntimeError(f"Incorrect model shape: {run_name}")
            label = f"B_seed{seed}_final"
            manifest["models"][label] = {
                "run": run_name, "checkpoint": str(model_path), "sha256": sha256(model_path)
            }
            print(f"\n{label}", flush=True)
            for mode in MODES:
                env = LaneStateBurstDropout(
                    AgentBMetaDriveEnv(cfg), target_fraction=0.30,
                    burst_length=3, rng_seed=DROPOUT_SEED_BASE, mask_value=0.5
                )
                rows = []
                try:
                    for scenario in manifest["validation_scenarios"]:
                        episode, decisions = evaluate_episode(
                            env, model, scenario, mode, label, int(cfg["horizon"])
                        )
                        rows.append(episode)
                        all_episodes.append(episode)
                        all_decisions.extend(decisions)
                finally:
                    env.close()
                stats = summary(rows)
                print(f"  SUMMARY {mode:15s}: success={stats['success']:.0%} "
                      f"route={stats['route']:.1%} offroad={stats['offroad']:.0%} "
                      f"collision={stats['collision']:.0%} "
                      f"mean_steps={stats['mean_steps']:.1f} "
                      f"mask={stats['masked_fraction']:.1%}", flush=True)
                if mode == "original_mask" and args.episodes == 50:
                    ref = FROZEN_REFERENCE[seed]
                    if (abs(stats["success"] - ref["success"]) > 1e-8
                            or abs(stats["offroad"] - ref["offroad"]) > 1e-8
                            or abs(stats["route"] - ref["route"]) > 0.008):
                        raise RuntimeError(
                            f"BASELINE REPRODUCIBILITY CHECK FAILED for {label}: "
                            f"expected success={ref['success']:.0%}, "
                            f"route={ref['route']:.1%}, offroad={ref['offroad']:.0%}. "
                            "STOP. Do not interpret intervention without fixing mismatch."
                        )
                    print("  BASELINE REPRODUCIBILITY CHECK: PASS", flush=True)
            baseline = {r["scenario"]: r for r in all_episodes
                        if r["model"] == label and r["mode"] == "original_mask"}
            for mode in MODES[1:]:
                current = [r for r in all_episodes if r["model"] == label and r["mode"] == mode]
                gain = [r["route_completion"] - baseline[r["scenario"]]["route_completion"]
                        for r in current]
                success_gain = sum(r["success"] - baseline[r["scenario"]]["success"] for r in current)
                print(f"  PAIRED {mode}: route_delta={np.mean(gain):+.1%} "
                      f"improved={sum(x > 0 for x in gain)}/{len(gain)} "
                      f"net_additional_successes={success_gain:+d}", flush=True)
        write_csv(output / "episodes.csv", all_episodes)
        write_csv(output / "decisions.csv", all_decisions)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        (output / "manifest_incomplete.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise
    print("\nAGENT B FORWARD-FILL DIAGNOSTIC COMPLETE", flush=True)
    print("Episodes CSV:", output / "episodes.csv", flush=True)
    print("Decisions CSV:", output / "decisions.csv", flush=True)
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
