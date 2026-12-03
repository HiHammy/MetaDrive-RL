"""Agent C LSTM-memory dependence diagnostic, using frozen validation checkpoints.

From C:\\Projects\\MetaDriveRL:
    .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_agent_c_memory_ablation --episodes 50

NO TRAINING. NO RESERVED TEST SEEDS. NO CHECKPOINT MODIFICATIONS.

Requires the already-installed agent_c.diagnose_agent_c_forward_fill_v3 module.
It deliberately reuses that module's tested episode simulator and per-scenario
RNG reset, so the original-mask baseline should reproduce the saved 50-scenario
results before we interpret LSTM ablations.

Compare the same RecurrentPPO checkpoint under:
  normal: carry its recurrent state from one decision to the next;
  reset_each_decision: zero/reset recurrent state every decision (OOD ablation).

Each memory setting is tested with:
  original_mask: 30% lane-state dropout, indices 1 & 2 replaced with 0.5;
  carry_index1: same dropout, but last valid index 1 is carried forward;
  clean: zero dropout, no observation imputation.

Important limitation: resetting a trained LSTM every step creates an input/
hidden-state distribution never seen during training. A degradation therefore
shows reliance on recurrent state, NOT by itself a clean causal estimate of
LSTM's advantage over a separately trained feedforward PPO.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import RESULTS, SPLITS, PROJECT_ROOT, environment_config
from agent_c.diagnose_agent_c_forward_fill_v3 import simulate, sha256

DROPOUT_SEED_BASE = 2_000_033
CHECKPOINTS = {
    "intermediate": ("C_10epoch_1434K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_1433600_steps"),
    "final": ("C_10epoch_final", "c_lane12_lstm64_burst3_p30_2m_s0", "final"),
}
CONDITIONS = ("original_mask", "carry_index1", "clean")
MEMORY = ("normal", "reset_each_decision")
# Archived, independently evaluated 50-scenario reference results.
REFERENCES_50 = {
    "C_10epoch_1434K": (0.28, 0.632, 0.34),
    "C_10epoch_final": (0.12, 0.351, 0.74),
}
# Independent previously saved normal-memory results for the 50-scenario conditions.
REFERENCES_50_BY_CONDITION = {
    "C_10epoch_1434K": {
        "original_mask": (0.28, 0.632, 0.34),
        "carry_index1": (0.42, 0.755, 0.12),
        "clean": (0.40, 0.758, 0.14),
    },
    "C_10epoch_final": {
        "original_mask": (0.12, 0.351, 0.74),
        "carry_index1": (0.22, 0.503, 0.56),
        "clean": (0.22, 0.510, 0.54),
    },
}
REFERENCES_10 = {
    "C_10epoch_1434K": (0.30, 0.737, 0.40),
    "C_10epoch_final": (0.00, 0.315, 1.00),
}


class ResetRecurrentStateEachDecision:
    """Call the SAME trained policy, but with reset memory at every step."""

    def __init__(self, model):
        self.model = model

    def predict(self, observation, *, state, episode_start, deterministic):
        return self.model.predict(
            observation,
            state=None,
            episode_start=np.array([True], dtype=bool),
            deterministic=deterministic,
        )


def avg(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50, help="First 1..50 validation scenarios")
    parser.add_argument("--checkpoint", choices=("intermediate", "final", "both"), default="intermediate")
    args = parser.parse_args()
    start, count = SPLITS["validation"]
    tstart, tcount = SPLITS["test_reserved"]
    if not (1 <= args.episodes <= min(count, 50)):
        parser.error("--episodes must be between 1 and 50")
    scenarios = list(range(start, start + args.episodes))
    if any(tstart <= s < tstart + tcount for s in scenarios):
        raise RuntimeError("Refusing to evaluate reserved test scenarios")

    selected = list(CHECKPOINTS) if args.checkpoint == "both" else [args.checkpoint]
    output = RESULTS / "diagnostics" / (
        f"memory_ablation_{args.checkpoint}_val{args.episodes}_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "LSTM memory dependence ablation; evaluation-only",
        "scenarios": scenarios,
        "training_checkpoints": selected,
        "input_conditions": CONDITIONS,
        "memory_modes": MEMORY,
        "dropout_target": 0.30,
        "dropout_seed_base": DROPOUT_SEED_BASE,
        "dropout_burst": 3,
        "mask_value": 0.5,
        "same_simulation_harness_as": "agent_c.diagnose_agent_c_forward_fill_v3.simulate",
        "clean_condition_uses_dropout_fraction_zero": True,
        "deterministic_policy": True,
        "reserved_test_untouched": True,
        "memory_reset_warning": "Resetting every step is OOD; performance difference is not standalone proof of positive memory benefit",
        "checkpoints": {},
    }
    episodes, decisions = [], []
    try:
        for key in selected:
            label, run_name, checkpoint_name = CHECKPOINTS[key]
            run_dir = RESULTS / run_name
            checkpoint = run_dir / "checkpoints" / (checkpoint_name + ".zip")
            metadata_path = run_dir / "run.json"
            if not checkpoint.is_file() or not metadata_path.is_file():
                raise FileNotFoundError(f"Missing Agent C checkpoint or run.json: {run_dir}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("status") != "complete" or metadata.get("training_seed") != 0:
                raise RuntimeError(f"Wrong Agent C training run: {run_name}")
            if metadata.get("kind") != "agent_c_recurrent_ppo_lane12_v1":
                raise RuntimeError("Incorrect Agent C training kind")
            sources = metadata.get("frozen_source_hashes", {})
            if set(sources) != {"agent_b_env.py", "lane_state_dropout.py"}:
                raise RuntimeError("Incomplete frozen source hash record")
            for filename, digest in sources.items():
                target = PROJECT_ROOT / "agent_b" / filename
                if not target.is_file() or sha256(target) != digest:
                    raise RuntimeError(f"Frozen source hash mismatch: {target}")
            model = RecurrentPPO.load(str(checkpoint), device="cpu")
            if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
                raise RuntimeError("Unexpected observation/action space")
            manifest["checkpoints"][label] = {"path": str(checkpoint), "sha256": sha256(checkpoint)}
            print(f"\n{label}", flush=True)
            grouped = {}
            for memory_mode in MEMORY:
                policy = model if memory_mode == "normal" else ResetRecurrentStateEachDecision(model)
                for condition in CONDITIONS:
                    fraction = 0.0 if condition == "clean" else 0.30
                    simulated_mode = "original_mask" if condition == "clean" else condition
                    env = LaneStateBurstDropout(
                        AgentBMetaDriveEnv(environment_config("validation")),
                        target_fraction=fraction,
                        burst_length=3,
                        rng_seed=DROPOUT_SEED_BASE,
                        mask_value=0.5,
                    )
                    current = []
                    try:
                        for scenario in scenarios:
                            outcome, step_rows = simulate(env, policy, scenario, simulated_mode, label)
                            outcome["memory_mode"] = memory_mode
                            outcome["input_condition"] = condition
                            current.append(outcome)
                            episodes.append(outcome)
                            for row in step_rows:
                                row["memory_mode"] = memory_mode
                                row["input_condition"] = condition
                            decisions.extend(step_rows)
                    finally:
                        env.close()
                    grouped[(memory_mode, condition)] = current
                    success = avg(current, "success")
                    route = avg(current, "route_completion")
                    offroad = avg(current, "offroad")
                    collision = avg(current, "any_collision")
                    steps = avg(current, "steps")
                    print(f"  SUMMARY {memory_mode:19s} {condition:14s}: "
                          f"success={success:.0%} route={route:.1%} offroad={offroad:.0%} "
                          f"collision={collision:.0%} mean_steps={steps:.1f}", flush=True)
                    if memory_mode == "normal":
                        expected = None
                        if args.episodes == 50:
                            expected = REFERENCES_50_BY_CONDITION[label][condition]
                        elif args.episodes == 10 and condition == "original_mask":
                            expected = REFERENCES_10[label]
                        if expected is not None:
                            exp_s, exp_r, exp_o = expected
                            if (abs(success - exp_s) > 0.001 or
                                    abs(route - exp_r) > 0.012 or
                                    abs(offroad - exp_o) > 0.001):
                                raise RuntimeError(
                                    f"BASELINE REPRODUCIBILITY CHECK FAILED for {label}/{condition}: "
                                    f"got {success:.1%}/{route:.1%}/{offroad:.1%}; "
                                    f"expected ~{exp_s:.1%}/{exp_r:.1%}/{exp_o:.1%}. "
                                    "Stop and investigate before interpreting ablations."
                                )
                            print(f"  BASELINE REPRODUCIBILITY CHECK: PASS ({condition})", flush=True)
            for condition in CONDITIONS:
                full = {r["scenario"]: r for r in grouped[("normal", condition)]}
                no_state = {r["scenario"]: r for r in grouped[("reset_each_decision", condition)]}
                diffs = [full[s]["route_completion"] - no_state[s]["route_completion"] for s in scenarios]
                net_success = sum(full[s]["success"] - no_state[s]["success"] for s in scenarios)
                print(f"  PAIRED retained_vs_reset {condition:14s}: "
                      f"route_delta={np.mean(diffs):+.1%} "
                      f"retained_better={sum(d > 0 for d in diffs)}/{len(diffs)} "
                      f"net_additional_successes={net_success:+d}", flush=True)
        save_csv(output / "episodes.csv", episodes)
        save_csv(output / "decisions.csv", decisions)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        (output / "manifest_incomplete.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise
    print("\nAGENT C LSTM MEMORY ABLATION COMPLETE", flush=True)
    print("Episodes CSV:", output / "episodes.csv", flush=True)
    print("Decisions CSV:", output / "decisions.csv", flush=True)
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
