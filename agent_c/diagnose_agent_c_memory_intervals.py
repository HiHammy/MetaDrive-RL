"""Validation-only Agent C LSTM state-reset interval diagnostic.

Run from C:\\Projects\\MetaDriveRL:
    .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_agent_c_memory_intervals --episodes 10

Reuses the baseline-reproducing simulation harness from
agent_c.diagnose_agent_c_forward_fill_v3, which must already be installed.

No retraining, checkpoint changes, or reserved test scenario access.

Important: resetting recurrent state at a fixed interval creates a deployment
condition the policy was not trained on. Differences show sensitivity to the
memory-reset schedule; they do not prove LSTM superiority or diagnose a bug.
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
# The normal and reset-every-decision references were independently observed
# using the already-validated memory-ablation script on 50 scenarios.
REFERENCES_50 = {
    ("intermediate", "original_mask", "retained"): (.28, .632, .34),
    ("intermediate", "original_mask", "reset_1"): (.18, .581, .56),
    ("intermediate", "clean", "retained"): (.40, .758, .14),
    ("intermediate", "clean", "reset_1"): (.18, .597, .52),
    ("final", "original_mask", "retained"): (.12, .351, .74),
    ("final", "original_mask", "reset_1"): (.22, .615, .38),
    ("final", "clean", "retained"): (.22, .510, .54),
    ("final", "clean", "reset_1"): (.28, .707, .26),
}
REFERENCES_10 = {
    ("intermediate", "original_mask", "retained"): (.30, .737, .40),
    ("final", "original_mask", "retained"): (.00, .315, 1.00),
}
SCHEDULES = (("retained", None), ("reset_50", 50),
             ("reset_20", 20), ("reset_5", 5), ("reset_1", 1))


class ResetEveryNDecisions:
    """Use frozen policy weights; reset its LSTM just before t=1, 1+N, 1+2N...

    The simulator supplies episode_start=True at the beginning of each scenario.
    This wrapper resets its own decision counter there as well.
    """
    def __init__(self, model, interval):
        if interval < 1:
            raise ValueError("interval must be positive")
        self.model = model
        self.interval = interval
        self.decisions_since_scenario_start = 0
        self.forced_resets = 0

    def predict(self, observation, *, state, episode_start, deterministic):
        if bool(np.asarray(episode_start).reshape(-1)[0]):
            self.decisions_since_scenario_start = 0
        force_reset = (self.decisions_since_scenario_start % self.interval == 0)
        if force_reset:
            # Exactly the same API operation as the previous reset_each_decision
            # diagnostic, generalized to a periodic schedule.
            state = None
            episode_start = np.array([True], dtype=bool)
            self.forced_resets += 1
        action, next_state = self.model.predict(
            observation, state=state, episode_start=episode_start,
            deterministic=deterministic,
        )
        self.decisions_since_scenario_start += 1
        return action, next_state


def average(rows, key):
    return float(np.mean([float(row[key]) for row in rows]))


def check_reference(key, condition, mode, rows, episodes):
    reference = (REFERENCES_50 if episodes == 50 else REFERENCES_10).get((key, condition, mode))
    if reference is None:
        return
    actual = (average(rows, "success"), average(rows, "route_completion"),
              average(rows, "offroad"))
    if (abs(actual[0] - reference[0]) > .001 or
        abs(actual[1] - reference[1]) > .012 or
        abs(actual[2] - reference[2]) > .001):
        raise RuntimeError(
            f"REPRODUCIBILITY CHECK FAILED: {key}/{condition}/{mode}: "
            f"got {actual[0]:.1%} success, {actual[1]:.1%} route, {actual[2]:.1%} offroad; "
            f"expected approximately {reference[0]:.1%}/{reference[1]:.1%}/{reference[2]:.1%}. "
            "Stop and investigate before interpreting interval results."
        )
    print(f"    REPRODUCIBILITY CHECK: PASS ({mode})", flush=True)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10, help="First N validation scenarios; 1..50")
    parser.add_argument("--checkpoint", choices=("both", "intermediate", "final"), default="both")
    parser.add_argument("--condition", choices=("both", "dropout", "clean"), default="both")
    args = parser.parse_args()
    vstart, vcount = SPLITS["validation"]
    tstart, tcount = SPLITS["test_reserved"]
    if not 1 <= args.episodes <= min(50, vcount):
        parser.error("--episodes must be between 1 and 50")
    scenarios = list(range(vstart, vstart + args.episodes))
    if any(tstart <= s < tstart + tcount for s in scenarios):
        raise RuntimeError("Refusing to access reserved final test scenarios")
    chosen_checkpoints = list(CHECKPOINTS) if args.checkpoint == "both" else [args.checkpoint]
    chosen_conditions = (["original_mask", "clean"] if args.condition == "both" else
                         ["original_mask"] if args.condition == "dropout" else ["clean"])
    output = RESULTS / "diagnostics" / (
        f"memory_intervals_{args.checkpoint}_{args.condition}_val{args.episodes}_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "purpose": "Evaluation-only LSTM periodic-reset sensitivity test",
        "scenario_seeds": scenarios,
        "checkpoints": {},
        "observation_conditions": chosen_conditions,
        "memory_intervals": dict(SCHEDULES),
        "policy": "deterministic",
        "dropout_target": .30,
        "dropout_burst": 3,
        "mask_value": .5,
        "dropout_seed_base": DROPOUT_SEED_BASE,
        "simulator": "agent_c.diagnose_agent_c_forward_fill_v3.simulate",
        "memory_schedule": "reset before decision 1, 1+N, 1+2N; never for retained",
        "reserved_test_untouched": True,
        "limitation": "Different hidden-state reset schedules are out-of-training-distribution; no claim of memory superiority or root cause",
    }
    rows = []
    decision_rows = []
    try:
        for key in chosen_checkpoints:
            label, run_name, checkpoint_name = CHECKPOINTS[key]
            run_dir = RESULTS / run_name
            ckpt = run_dir / "checkpoints" / f"{checkpoint_name}.zip"
            run_json = run_dir / "run.json"
            if not ckpt.is_file() or not run_json.is_file():
                raise FileNotFoundError(f"Missing checkpoint or run metadata: {run_dir}")
            run = json.loads(run_json.read_text(encoding="utf-8"))
            if (run.get("status") != "complete" or run.get("training_seed") != 0 or
                run.get("kind") != "agent_c_recurrent_ppo_lane12_v1"):
                raise RuntimeError(f"Incorrect training run: {run_name}")
            for fname, digest in run.get("frozen_source_hashes", {}).items():
                source = PROJECT_ROOT / "agent_b" / fname
                if not source.is_file() or sha256(source) != digest:
                    raise RuntimeError(f"Frozen Agent B source mismatch: {source}")
            model = RecurrentPPO.load(str(ckpt), device="cpu")
            if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
                raise RuntimeError("Unexpected policy observation/action dimensions")
            manifest["checkpoints"][key] = {"path": str(ckpt), "sha256": sha256(ckpt)}
            print(f"\n{label}", flush=True)
            for condition in chosen_conditions:
                print(f"  CONDITION {condition}", flush=True)
                groups = {}
                for mode, interval in SCHEDULES:
                    policy = model if interval is None else ResetEveryNDecisions(model, interval)
                    env = LaneStateBurstDropout(
                        AgentBMetaDriveEnv(environment_config("validation")),
                        target_fraction=(0.0 if condition == "clean" else 0.30),
                        burst_length=3, rng_seed=DROPOUT_SEED_BASE, mask_value=.5,
                    )
                    condition_rows = []
                    try:
                        for scenario in scenarios:
                            episode, decisions = simulate(env, policy, scenario, "original_mask", label)
                            episode.update({"checkpoint": key, "condition": condition,
                                            "memory_mode": mode, "reset_interval": interval or "retained"})
                            condition_rows.append(episode)
                            rows.append(episode)
                            for d in decisions:
                                d.update({"checkpoint": key, "condition": condition, "memory_mode": mode})
                            decision_rows.extend(decisions)
                    finally:
                        env.close()
                    groups[mode] = {r["scenario"]: r for r in condition_rows}
                    success = average(condition_rows, "success")
                    route = average(condition_rows, "route_completion")
                    offroad = average(condition_rows, "offroad")
                    collision = average(condition_rows, "any_collision")
                    steps = average(condition_rows, "steps")
                    print(f"    SUMMARY {mode:9s}: success={success:.0%} route={route:.1%} "
                          f"offroad={offroad:.0%} collision={collision:.0%} mean_steps={steps:.1f}",
                          flush=True)
                    check_reference(key, condition, mode, condition_rows, args.episodes)
                retained = groups["retained"]
                for mode, interval in SCHEDULES[1:]:
                    varied = groups[mode]
                    diffs = [varied[s]["route_completion"] - retained[s]["route_completion"]
                             for s in scenarios]
                    net_success = sum(varied[s]["success"] - retained[s]["success"] for s in scenarios)
                    print(f"    PAIRED {mode:9s} vs retained: "
                          f"mean_route_delta={np.mean(diffs):+.1%} "
                          f"reset_better={sum(d > 0 for d in diffs)}/{len(diffs)} "
                          f"net_additional_successes={net_success:+d}", flush=True)
        write_csv(output / "episodes.csv", rows)
        write_csv(output / "decisions.csv", decision_rows)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        write_csv(output / "episodes_partial.csv", rows)
        write_csv(output / "decisions_partial.csv", decision_rows)
        (output / "manifest_incomplete.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise
    print("\nAGENT C LSTM MEMORY INTERVAL DIAGNOSTIC COMPLETE", flush=True)
    print("Episodes CSV:", output / "episodes.csv", flush=True)
    print("Decisions CSV:", output / "decisions.csv", flush=True)
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
