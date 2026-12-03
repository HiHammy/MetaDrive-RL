"""Exploratory seeds 5..19: otherwise frozen original Agent C trainer.

Only changes relative to the original C trainer: permitted seed range,
source and validation of same-seed newly completed Agent B reference,
and explicit source/provenance annotations. No PPO/model/environment/dropout
logic was changed. Do not use for the 5-seed primary report.
"""

r"""Agent C: controlled RecurrentPPO training under paired lane-state dropout.

Run from the MetaDriveRL project root:
  .\.venv\Scripts\python.exe -m agent_c.train_agent_c --run c_benchmark_2048_s0 --seed 0 --steps 2048 --n-steps 2048

This script NEVER resumes or overwrites an existing run directory.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as pkgmeta
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import (
    PROJECT_ROOT, RESULTS, TRAINING_SEEDS, ENV_CONFIG, SPLITS,
    B_PPO_REFERENCE, REFERENCE_ACTUAL_STEPS, environment_config,
)
from agent_c.agent_c_env import AgentCTrainingEnv


class MilestoneCallback(BaseCallback):
    def __init__(self, milestone_steps: int):
        super().__init__()
        self.milestone_steps = milestone_steps

    def _on_step(self):
        if self.num_timesteps % self.milestone_steps == 0:
            print(f"COLLECTED {self.num_timesteps:,} environment steps", flush=True)
        return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def git_info():
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "status", "--short"],
            text=True, stderr=subprocess.DEVNULL,
        )
        return {"commit": commit, "status": status}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "status": "Git unavailable; files snapshotted"}


def verify_frozen_controls():
    """Fail if files supplying B's environment/dropout have drifted."""
    source_dir = (
        PROJECT_ROOT / "frozen" / "agent_b_lane12_v1" / "active_refined_source"
    )
    hashes = {}
    for name in ("agent_b_env.py", "lane_state_dropout.py"):
        current = PROJECT_ROOT / "agent_b" / name
        frozen = source_dir / name
        if not current.is_file() or not frozen.is_file():
            raise FileNotFoundError(f"Required controlled source missing: {name}")
        current_hash = sha256_file(current)
        frozen_hash = sha256_file(frozen)
        if current_hash != frozen_hash:
            raise RuntimeError(f"Agent B source drift detected: {name}; refusing to train")
        hashes[name] = current_hash
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Unique run directory name")
    parser.add_argument("--seed", type=int, required=True, choices=tuple(range(5, 20)))
    parser.add_argument("--steps", type=int, required=True, help="Requested total steps")
    parser.add_argument("--n-steps", type=int, default=20_480, help="Rollout length")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--milestone-steps", type=int, default=512)
    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", args.run):
        parser.error("--run must be a simple unique name (letters, digits, _ or -)")
    if args.steps < 1 or args.n_steps < 2 or args.batch_size < 2 or args.n_epochs < 1:
        parser.error("Steps, rollout, batch and epoch counts must be positive")
    if args.batch_size > args.n_steps:
        parser.error("Batch size cannot exceed rollout length for one environment")
    if args.milestone_steps < 1:
        parser.error("--milestone-steps must be positive")

    # Validate dependencies and frozen input files BEFORE creating results.
    versions = {name: pkgmeta.version(name) for name in (
        "stable-baselines3", "sb3-contrib", "metadrive-simulator", "gymnasium", "torch", "numpy"
    )}
    if versions["stable-baselines3"] != "2.5.0" or versions["sb3-contrib"] != "2.5.0":
        raise RuntimeError("Expected stable-baselines3 and sb3-contrib both at 2.5.0")
    source_hashes = verify_frozen_controls()

    ppo = deepcopy(B_PPO_REFERENCE)
    ppo["n_steps"] = args.n_steps
    ppo["batch_size"] = args.batch_size
    ppo["n_epochs"] = args.n_epochs
    ppo["policy_kwargs"].update({
        "lstm_hidden_size": 64,
        "n_lstm_layers": 1,
        "shared_lstm": False,
        "enable_critic_lstm": True,
    })

    # Expansion-only: require the *matching newly trained* B run before any output is created.
    b_reference_path = (
        PROJECT_ROOT / "results" / "agent_b"
        / f"b_lane12_burst3_p30_2m_s{args.seed}" / "run.json"
    )
    if not b_reference_path.is_file():
        raise FileNotFoundError(f"Matching completed Agent B reference required: {b_reference_path}")
    with b_reference_path.open(encoding="utf-8") as fh:
        b_reference = json.load(fh)
    if not (
        b_reference.get("status") == "complete"
        and b_reference.get("seed") == args.seed
        and b_reference.get("actual_steps") == REFERENCE_ACTUAL_STEPS
        and b_reference.get("env_overrides") == ENV_CONFIG
        and b_reference.get("splits") == SPLITS
        and b_reference.get("ppo") == B_PPO_REFERENCE
    ):
        raise RuntimeError("Expanded Agent C: matching B reference incomplete or recipe mismatch")
    bdrop = b_reference.get("lane_state_dropout", {})
    if not (
        bdrop.get("masked_indices") == [1, 2]
        and bdrop.get("mask_value") == 0.5
        and bdrop.get("target_decision_fraction") == 0.30
        and bdrop.get("burst_length_decisions") == 3
        and bdrop.get("independent_rng_seed") == 1_000_033 + args.seed
    ):
        raise RuntimeError("Expanded Agent C: matching B reference dropout mismatch")

    run_dir = RESULTS / args.run
    run_dir.mkdir(parents=True, exist_ok=False)
    ckpt = run_dir / "checkpoints"
    src = run_dir / "source"
    ckpt.mkdir()
    src.mkdir()
    for path in (
        PROJECT_ROOT / "agent_c" / "train_agent_c.py",
        Path(__file__).resolve(),
        PROJECT_ROOT / "agent_c" / "agent_c_config.py",
        PROJECT_ROOT / "agent_c" / "agent_c_env.py",
        PROJECT_ROOT / "agent_b" / "agent_b_env.py",
        PROJECT_ROOT / "agent_b" / "lane_state_dropout.py",
    ):
        shutil.copy2(path, src / path.name)
    frozen_ref = b_reference_path
    shutil.copy2(frozen_ref, src / "frozen_B_reference_run.json")

    md = {
        "status": "initializing",
        "expanded_study": "exploratory_20seed_extension",
        "expanded_training_source": "exp20v3.train_c_extension",
        "B_reference_type": "matching_complete_new_B_run",
        "B_reference_path": str(b_reference_path),
        "B_reference_sha256": sha256_file(b_reference_path),
        "kind": "agent_c_recurrent_ppo_lane12_v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "training_seed": args.seed,
        "training_seed_selection": "np.random.RandomState(seed) from frozen B",
        "dropout_seed": 1_000_033 + args.seed,
        "lane_state_dropout": {
            "indices": [1, 2], "mask_value": 0.5,
            "target_fraction": 0.3, "burst_length": 3,
        },
        "algorithm": "RecurrentPPO",
        "policy": "MlpLstmPolicy",
        "effective_ppo": ppo,
        "env_overrides": ENV_CONFIG,
        "splits": SPLITS,
        "requested_steps": args.steps,
        "agent_B_reference_actual_steps": REFERENCE_ACTUAL_STEPS,
        "device": "cpu",
        "versions": versions,
        "frozen_source_hashes": source_hashes,
        "frozen_B_reference_run_sha256": sha256_file(frozen_ref),
        "git": git_info(),
        "normalization": "No VecNormalize; simulator observations",
        "training_environment": "AgentCTrainingEnv(AgentBMetaDriveEnv)",
        "optional_reward_shaping": "off, as frozen B",
    }
    write_json(run_dir / "run.json", md)

    env = None
    model = None
    start = time.perf_counter()
    error = None
    try:
        base = AgentCTrainingEnv(environment_config("train"), training_seed=args.seed)
        dropout = LaneStateBurstDropout(
            base, target_fraction=0.30, burst_length=3,
            rng_seed=1_000_033 + args.seed, mask_value=0.5,
        )
        env = Monitor(dropout, filename=str(run_dir / "train.monitor.csv"))
        # Keep access to statistics even after wrapping in Monitor.
        model = RecurrentPPO(
            "MlpLstmPolicy", env, seed=args.seed,
            device="cpu", verbose=0, **ppo,
        )
        md["parameter_count"] = sum(p.numel() for p in model.policy.parameters())
        md["effective_env_config"] = dict(base.config)
        model.set_logger(configure(str(run_dir / "logs"), ["stdout", "csv"]))
        model.save(str(ckpt / "untrained"))
        md["status"] = "training"
        write_json(run_dir / "run.json", md)

        print(f"AGENT C: {args.run} | seed={args.seed} | steps={args.steps:,} | "
              f"rollout={args.n_steps:,} | batch={args.batch_size} | epochs={args.n_epochs}",
              flush=True)
        print(f"Model parameters: {md['parameter_count']:,}; run dir: {run_dir}", flush=True)
        callbacks = CallbackList([
            MilestoneCallback(args.milestone_steps),
            CheckpointCallback(
                save_freq=args.n_steps,
                save_path=str(ckpt), name_prefix="agent_c",
            ),
        ])
        model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=5)
        model.save(str(ckpt / "final"))
        md["status"] = "complete"
    except KeyboardInterrupt:
        md["status"] = "interrupted"
        if model is not None:
            model.save(str(ckpt / "interrupted"))
        print("Interrupted checkpoint saved", flush=True)
    except Exception:
        md["status"] = "failed"
        error = traceback.format_exc()
        md["error"] = error
        raise
    finally:
        md["actual_steps"] = int(model.num_timesteps) if model is not None else 0
        md["elapsed_seconds"] = time.perf_counter() - start
        md["overall_steps_per_second"] = (
            md["actual_steps"] / max(md["elapsed_seconds"], 1e-9)
        )
        if env is not None:
            md["dropout_observed"] = dropout.statistics()
        write_json(run_dir / "run.json", md)
        if env is not None:
            env.close()
        print(f"Status={md['status']} steps={md['actual_steps']:,} "
              f"elapsed={md['elapsed_seconds']:.1f}s "
              f"throughput={md['overall_steps_per_second']:.2f} steps/s", flush=True)
        print(f"Results: {run_dir}", flush=True)

    if md["status"] != "complete":
        raise SystemExit(130)


if __name__ == "__main__":
    main()
