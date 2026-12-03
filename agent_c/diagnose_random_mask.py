"""Matched, validation-only random-masking sensitivity experiment for frozen Agent B/C.

Put this file in agent_c/ and run, from the MetaDriveRL project root:

  .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_random_mask --episodes 10 --models B0 C0 C4
  .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_random_mask --episodes 50 --models B0 B1 C0 C1 C2 C3 C4

Tests models ALREADY TRAINED with constant 0.5 masking. During validation
only, changes replacement of missing paired lane-state observations 1 and 2:
  - fixed05: original 0.5/0.5 baseline (unaltered)
  - uniform_step: new independently drawn U(0,1) pair each masked decision
  - uniform_outage: one U(0,1) pair held for each contiguous masked outage
  - carry_index1: carry last observed index 1; index 2 remains 0.5 (positive control)

The MetaDrive dropout wrapper still controls WHEN observations are missing;
this script changes only WHAT values reach the policy during those decisions.
No private unmasked ground truth is used. The random replacement RNG is
independent from the dropout RNG; both are reseeded per validation scenario.
This tests out-of-training-distribution observation handling, NOT the impact
of training from scratch using random masks. The test split 2000-2099 is barred.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import PROJECT_ROOT, RESULTS, SPLITS, environment_config
from agent_c.evaluate_agent_c import verify_training_and_sources

DROPOUT_SEED_BASE = 2_000_033
REPLACEMENT_SEED_BASE = 6_700_033
SOURCE_SHA256 = {
    "agent_b_env.py": "27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b",
    "lane_state_dropout.py": "e58aae4a8d41ecc9fe7f43c434f5b7051efd86a0a04e38a7a7cbb00ddfeb1a6b",
}
MODES = ("fixed05", "uniform_step", "uniform_outage", "carry_index1")
# Established 50-scenario validation baselines, from final checkpoints.
# Validation anchors detect accidental environment/policy differences.
REFERENCE = {
    "B0": (.58, .829884243392272, .08),
    "B1": (.56, .7916424022637766, .16),
    "C0": (.12, .351076, .74),
    "C1": (.00, .246541, .96),
    "C2": (.14, .510133, .58),
    "C3": (.26, .607882, .42),
    "C4": (.32, .702139, .26),
}
FLAGS = ("out_of_road", "crash_vehicle", "crash_object", "crash_building", "crash_human", "crash_sidewalk")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def verify_frozen_sources():
    for name, expected in SOURCE_SHA256.items():
        path = PROJECT_ROOT / "agent_b" / name
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Frozen Agent B source changed: {path}")


def load_model(code):
    model_type, seed = code[0], int(code[1:])
    if model_type == "B":
        run = f"b_lane12_burst3_p30_2m_s{seed}"
        folder = PROJECT_ROOT / "results" / "agent_b" / run
    else:
        run = f"c_lane12_lstm64_burst3_p30_2m_s{seed}"
        folder = RESULTS / run
    ckpt = folder / "checkpoints" / "final.zip"
    meta_path = folder / "run.json"
    if not ckpt.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Model files missing: {folder}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("status") != "complete" or meta.get("actual_steps") != 2_007_040:
        raise RuntimeError(f"Incomplete or mismatched training metadata: {run}")
    if model_type == "C":
        if meta.get("training_seed") != seed:
            raise RuntimeError(f"Training seed mismatch: {run}")
        verify_training_and_sources(meta)
        model = RecurrentPPO.load(str(ckpt), device="cpu")
        cfg = environment_config("validation")
    else:
        drop = meta.get("lane_state_dropout", {})
        if (meta.get("seed") != seed or drop.get("masked_indices") != [1, 2]
            or drop.get("mask_value") != .5
            or drop.get("burst_length_decisions") != 3
            or float(drop.get("target_decision_fraction", -1)) != .3
            or meta.get("splits", {}).get("validation") != [1000, 50]
            or meta.get("splits", {}).get("test_reserved") != [2000, 100]):
            raise RuntimeError(f"Unexpected frozen B training configuration: {run}")
        model = PPO.load(str(ckpt), device="cpu")
        cfg = json.loads(json.dumps(meta["env_overrides"]))
        cfg.update(start_seed=1000, num_scenarios=50)
    if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
        raise RuntimeError(f"Model observation/action mismatch: {run}")
    if int(model.num_timesteps) != 2_007_040:
        raise RuntimeError(f"Model checkpoint training steps mismatch: {run}")
    return model, cfg, {"run": run, "checkpoint": str(ckpt), "sha256": sha256(ckpt)}


class Replacement:
    """Policy-only replacement, tracking contiguous outages and valid history."""
    def __init__(self, mode, rng):
        self.mode = mode
        self.rng = rng
        self.was_masked = False
        self.current = None
        self.last1 = None
        self.generated = 0

    def apply(self, obs, masked):
        supplied = np.array(obs, copy=True)
        if not masked:
            self.last1 = float(obs[1])
            self.current = None
        elif self.mode == "uniform_step":
            supplied[[1, 2]] = self.rng.uniform(0., 1., size=2)
            self.generated += 1
        elif self.mode == "uniform_outage":
            if not self.was_masked or self.current is None:
                self.current = self.rng.uniform(0., 1., size=2)
                self.generated += 1
            supplied[[1, 2]] = self.current
        elif self.mode == "carry_index1" and self.last1 is not None:
            supplied[1] = self.last1
        self.was_masked = bool(masked)
        return supplied


def rollout(env, model, code, mode, scenario, horizon):
    # Frozen baseline's dropout schedule: independent per-scenario reseeding.
    env.rng = np.random.default_rng(DROPOUT_SEED_BASE + scenario)
    env.rng_seed = DROPOUT_SEED_BASE + scenario
    generator = np.random.default_rng(REPLACEMENT_SEED_BASE + scenario)
    replacement = Replacement(mode, generator)
    pre_count = env.masked_decisions
    obs, _ = env.reset(seed=scenario)
    masked = env.masked_decisions != pre_count
    lstm_state = None
    episode_start = np.array([True], dtype=bool)
    flags = dict.fromkeys(FLAGS, False)
    reward_total = 0.0
    masked_count = 0
    rows = []
    for step in range(1, horizon + 1):
        obs = np.asarray(obs)
        if obs.shape != (275,) or not np.isfinite(obs).all():
            raise RuntimeError(f"Bad observation {code}/{mode}/{scenario}/{step}")
        policy_obs = replacement.apply(obs, masked)
        masked_count += int(masked)
        if code[0] == "C":
            action, lstm_state = model.predict(policy_obs, state=lstm_state,
                                               episode_start=episode_start, deterministic=True)
            episode_start[0] = False
        else:
            action, _ = model.predict(policy_obs, deterministic=True)
        action = np.asarray(action).reshape(-1)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError(f"Bad action {code}/{mode}/{scenario}/{step}: {action}")
        rows.append({
            "model": code, "mode": mode, "scenario": scenario, "step": step,
            "masked": int(masked),
            "original_index1": float(obs[1]), "supplied_index1": float(policy_obs[1]),
            "original_index2": float(obs[2]), "supplied_index2": float(policy_obs[2]),
            "steer": float(action[0]), "longitudinal": float(action[1]),
        })
        pre_count = env.masked_decisions
        obs, reward, terminated, truncated, info = env.step(action)
        reward_total += float(reward)
        for flag in FLAGS:
            flags[flag] |= bool(info.get(flag, False))
        if terminated or truncated:
            break
        masked = env.masked_decisions != pre_count
    else:
        raise RuntimeError(f"Episode exceeded horizon: {code}/{mode}/{scenario}")
    epi = {
        "model": code, "mode": mode, "scenario": scenario,
        "success": int(bool(info.get("arrive_dest", False))),
        "route_completion": float(info["route_completion"]),
        "offroad": int(flags["out_of_road"]),
        "any_collision": int(any(flags[k] for k in FLAGS if k.startswith("crash_"))),
        "steps": step, "reward": reward_total,
        "masked_steps": masked_count, "mask_fraction": masked_count / step,
        "replacement_draws": replacement.generated,
    }
    return epi, rows


def summarize(episodes):
    def m(key): return float(np.mean([r[key] for r in episodes]))
    return {"success": m("success"), "route": m("route_completion"),
            "offroad": m("offroad"), "collision": m("any_collision"),
            "mean_steps": m("steps"),
            "masked_fraction": sum(r["masked_steps"] for r in episodes) / sum(r["steps"] for r in episodes)}


def write_csv(path, data):
    if data:
        with path.open("w", newline="", encoding="utf-8") as handle:
            w = csv.DictWriter(handle, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10, help="First N validation scenarios, 1..50")
    parser.add_argument("--models", nargs="+", default=["B0", "C0", "C4"],
                        help="B0..B1 and C0..C4. Default B0 C0 C4.")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 50:
        parser.error("Episodes must be 1..50")
    if any(not re.fullmatch(r"(?:B[01]|C[0-4])", a) for a in args.models):
        parser.error("Models must be B0, B1 or C0..C4")
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicated model in --models")
    vstart, vcount = SPLITS["validation"]
    tstart, tcount = SPLITS["test_reserved"]
    scenarios = list(range(vstart, vstart + args.episodes))
    if any(tstart <= s < tstart + tcount for s in scenarios):
        raise RuntimeError("Reserved test split would be used; aborting")
    if (vstart, vcount) != (1000, 50) or (tstart, tcount) != (2000, 100):
        raise RuntimeError("Validation/test split changed; aborting")
    verify_frozen_sources()
    output = RESULTS / "diagnostics" / (
        f"random_mask_val{args.episodes}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "Evaluation-only random mask intervention; does NOT retrain models",
        "model_codes": args.models, "scenarios": scenarios,
        "modes": MODES, "original_train_mask": 0.5,
        "random_replacements": "Independent U(0,1) for both indices per masked decision/outage",
        "per_burst_definition": "Contiguous masked segment (without clean decisions)",
        "dropout_target": 0.3, "dropout_burst_length": 3,
        "dropout_seed_base": DROPOUT_SEED_BASE,
        "replacement_seed_base": REPLACEMENT_SEED_BASE,
        "policy": "deterministic; normal recurrent state retention for C",
        "simulator": "Persistent environment per model/mode; per-scenario dropout RNG reset",
        "reserved_test_untouched": True, "models": {},
        "frozen_source_hashes": SOURCE_SHA256,
    }
    all_episodes, all_steps = [], []
    try:
        for code in args.models:
            model, cfg, record = load_model(code)
            manifest["models"][code] = record
            print(f"\n{code} | {record['run']}", flush=True)
            for mode in MODES:
                env = LaneStateBurstDropout(
                    AgentBMetaDriveEnv(cfg), target_fraction=.30, burst_length=3,
                    rng_seed=DROPOUT_SEED_BASE, mask_value=.5,
                )
                subgroup = []
                try:
                    for scenario in scenarios:
                        episode, decisions = rollout(env, model, code, mode, scenario, int(cfg["horizon"]))
                        subgroup.append(episode)
                        all_episodes.append(episode)
                        all_steps.extend(decisions)
                finally:
                    env.close()
                stats = summarize(subgroup)
                print(f"  SUMMARY {mode:15s}: success={stats['success']:.0%} "
                      f"route={stats['route']:.1%} offroad={stats['offroad']:.0%} "
                      f"collision={stats['collision']:.0%} mask={stats['masked_fraction']:.1%}",
                      flush=True)
                if mode == "fixed05" and args.episodes == 50:
                    ref_s, ref_r, ref_o = REFERENCE[code]
                    if (abs(stats["success"] - ref_s) > 1e-8 or
                            abs(stats["route"] - ref_r) > .008 or
                            abs(stats["offroad"] - ref_o) > 1e-8):
                        raise RuntimeError(
                            f"BASELINE REPRODUCIBILITY CHECK FAILED for {code}. "
                            f"Expected success/route/offroad {ref_s:.0%}, {ref_r:.1%}, {ref_o:.0%}; "
                            f"got {stats['success']:.0%}, {stats['route']:.1%}, {stats['offroad']:.0%}. "
                            "Stop and inspect before interpreting random modes.")
                    print("  BASELINE REPRODUCIBILITY CHECK: PASS", flush=True)
            baseline = {r["scenario"]: r for r in all_episodes if r["model"] == code and r["mode"] == "fixed05"}
            for mode in MODES[1:]:
                selected = [r for r in all_episodes if r["model"] == code and r["mode"] == mode]
                differences = [r["route_completion"] - baseline[r["scenario"]]["route_completion"]
                               for r in selected]
                delta_success = sum(r["success"] - baseline[r["scenario"]]["success"] for r in selected)
                print(f"  PAIRED {mode:15s}: route_delta={np.mean(differences):+.1%} "
                      f"improved={sum(d > 0 for d in differences)}/{len(differences)} "
                      f"net_successes={delta_success:+d}", flush=True)
        write_csv(output / "episodes.csv", all_episodes)
        write_csv(output / "decisions.csv", all_steps)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        (output / "manifest_incomplete.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise
    print("\nRANDOM-MASK DIAGNOSTIC COMPLETE", flush=True)
    print("Episodes CSV:", output / "episodes.csv", flush=True)
    print("Decisions CSV:", output / "decisions.csv", flush=True)
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
