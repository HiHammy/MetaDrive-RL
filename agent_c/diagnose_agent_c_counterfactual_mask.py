"""Read-only counterfactual observation-mask sensitivity for Agent C.

From C:\\Projects\\MetaDriveRL run:
    .\\.venv\\Scripts\\python.exe -m agent_c.diagnose_agent_c_counterfactual_mask

For policy states reached during 10 validation scenarios with 30% lane dropout,
compare deterministic steering using the same LSTM state and same observation,
except for masking index 1, index 2, or both. Only clean observations are
counterfactually perturbed. The original policy action/state advances the
real simulation; counterfactual states/actions are discarded.

No gradient updates, model saves, reward changes, or reserved-test access.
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

SCENARIOS = tuple(range(1000, 1010))
DROPOUT_SEED_BASE = 2_000_033
SAMPLE_EVERY_N_CLEAN_DECISIONS = 5
MODELS = (
    ("D1_3epoch_614K", "c_diag_epochs3_614400_s0", "agent_c_614400_steps"),
    ("C_10epoch_614K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_614400_steps"),
    ("C_10epoch_1434K", "c_lane12_lstm64_burst3_p30_2m_s0", "agent_c_1433600_steps"),
    ("C_10epoch_final", "c_lane12_lstm64_burst3_p30_2m_s0", "final"),
)


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clone_state(state):
    """Copy both actor and critic hidden/cell memory, retaining tuple type."""
    if state is None:
        return None
    if isinstance(state, tuple) and hasattr(state, "_fields"):
        return type(state)(*(clone_state(member) for member in state))
    if isinstance(state, tuple):
        return tuple(clone_state(member) for member in state)
    if isinstance(state, list):
        return [clone_state(member) for member in state]
    return np.array(state, copy=True)


def action_for(model, observation, lstm_state, episode_start):
    action, new_state = model.predict(
        observation, state=clone_state(lstm_state),
        episode_start=np.array(episode_start, copy=True), deterministic=True,
    )
    action = np.asarray(action).reshape(-1)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise RuntimeError(f"Bad policy action: {action}")
    return action, new_state


def run_model(model, label):
    env = LaneStateBurstDropout(
        AgentBMetaDriveEnv(environment_config("validation")),
        target_fraction=0.30, burst_length=3,
        rng_seed=DROPOUT_SEED_BASE, mask_value=0.5,
    )
    all_rows = []
    summary = []
    try:
        for scenario in SCENARIOS:
            dropout_seed = DROPOUT_SEED_BASE + scenario
            env.rng = np.random.default_rng(dropout_seed)
            env.rng_seed = dropout_seed
            obs, _ = env.reset(seed=scenario)
            state = None
            episode_start = np.array([True], dtype=bool)
            clean_counter = 0
            scenario_rows = []
            horizon = environment_config("validation")["horizon"]
            finished = False
            for step in range(1, horizon + 1):
                obs = np.asarray(obs)
                is_masked = (float(obs[1]) == 0.5 and float(obs[2]) == 0.5)
                # Preserve the actual policy action and resulting state.
                actual_action, actual_next_state = action_for(model, obs, state, episode_start)
                if not is_masked:
                    clean_counter += 1
                    if clean_counter % SAMPLE_EVERY_N_CLEAN_DECISIONS == 0:
                        interventions = {
                            "mask_index1_only": (1,),
                            "mask_index2_only": (2,),
                            "mask_both": (1, 2),
                        }
                        for name, indices in interventions.items():
                            artificial = np.array(obs, copy=True)
                            for index in indices:
                                artificial[index] = 0.5
                            hypothetical_action, _ = action_for(
                                model, artificial, state, episode_start
                            )
                            scenario_rows.append({
                                "model": label,
                                "scenario": scenario,
                                "decision": step,
                                "intervention": name,
                                "lane_before": float(obs[1]),
                                "heading_before": float(obs[2]),
                                "steer_actual": float(actual_action[0]),
                                "steer_hypothetical": float(hypothetical_action[0]),
                                "delta_steer": float(hypothetical_action[0] - actual_action[0]),
                                "longitudinal_actual": float(actual_action[1]),
                                "longitudinal_hypothetical": float(hypothetical_action[1]),
                            })
                obs, reward, terminated, truncated, info = env.step(actual_action)
                state = actual_next_state
                episode_start[0] = False
                if terminated or truncated:
                    finished = True
                    break
            if not finished:
                raise RuntimeError(f"Scenario {scenario} exceeded horizon")
            all_rows.extend(scenario_rows)
            summary.append({"scenario": scenario, "sampled_decisions": len(scenario_rows) // 3})
            print(f"  {scenario}: {len(scenario_rows) // 3} clean observations sampled", flush=True)
    finally:
        env.close()
    return all_rows, summary


def main():
    val_start, val_count = SPLITS["validation"]
    test_start, test_count = SPLITS["test_reserved"]
    if any(not(val_start <= s < val_start + val_count) or
           test_start <= s < test_start + test_count for s in SCENARIOS):
        raise ValueError("Scenario split violation")
    out_dir = RESULTS / "diagnostics" / (
        "counterfactual_mask_val10_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    all_rows = []
    manifest = {"scenarios": SCENARIOS, "dropout_fraction": 0.30,
                "sample_every_n_clean_decisions": SAMPLE_EVERY_N_CLEAN_DECISIONS,
                "checkpoints": {},
                "method": "Same observation and pre-action LSTM state. Only indices 1 and/or 2 changed. Counterfactual states discarded."}
    for label, run, name in MODELS:
        ckpt = RESULTS / run / "checkpoints" / (name + ".zip")
        meta = RESULTS / run / "run.json"
        if not ckpt.is_file() or not meta.is_file():
            raise FileNotFoundError(str(ckpt))
        md = json.loads(meta.read_text(encoding="utf-8"))
        if md.get("status") != "complete" or md.get("training_seed") != 0:
            raise RuntimeError(f"Unexpected run metadata for {label}")
        model = RecurrentPPO.load(str(ckpt), device="cpu")
        if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
            raise RuntimeError(f"Unexpected model shape for {label}")
        manifest["checkpoints"][label] = {"path": str(ckpt), "sha256": hash_file(ckpt)}
        print(f"\n{label}", flush=True)
        rows, episodes = run_model(model, label)
        all_rows.extend(rows)
        print(f"  sampled clean policy states: {len(rows) // 3}")
        for intervention in ("mask_index1_only", "mask_index2_only", "mask_both"):
            deltas = [r["delta_steer"] for r in rows if r["intervention"] == intervention]
            if not deltas:
                raise RuntimeError(f"No clean samples for {label}")
            print(f"  {intervention:19s}: n={len(deltas)} "
                  f"mean delta={float(np.mean(deltas)):+.4f} "
                  f"mean |delta|={float(np.mean(np.abs(deltas))):.4f} "
                  f"fraction negative={float(np.mean(np.array(deltas) < 0)):.1%}", flush=True)
    with (out_dir / "counterfactual_actions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\nCOUNTERFACTUAL MASK DIAGNOSTIC COMPLETE", flush=True)
    print(f"Saved: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
