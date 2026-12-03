"""Matched randomized-mask PPO (B) / RecurrentPPO (C) training pilot.

Run from MetaDriveRL project root, e.g.:
  .\\.venv\\Scripts\\python.exe -m agent_random.train_random --algorithm B --seed 0 --preflight
  .\\.venv\\Scripts\\python.exe -m agent_random.train_random --algorithm B --seed 0 --steps 20480 --run b_random_smoke_s0
  .\\.venv\\Scripts\\python.exe -m agent_random.train_random --algorithm B --seed 0 --run b_random_outage_p30_2m_s0

No baseline source files or frozen runs are modified. New results live in
results/agent_random/<unique-run>. Training cannot overwrite existing runs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as pkgmeta
import json
from pathlib import Path
import re
import shutil
import time
import traceback

from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from agent_c.agent_c_config import (PROJECT_ROOT, SPLITS, ENV_CONFIG,
                                     B_PPO_REFERENCE, REFERENCE_ACTUAL_STEPS,
                                     environment_config)
from agent_c.agent_c_env import AgentCTrainingEnv
from agent_random.random_dropout import UniformOutageDropout

RESULTS = PROJECT_ROOT / "results" / "agent_random"
DROPOUT_SEED_BASE = 1_000_033
REPLACEMENT_SEED_BASE = 6_700_033
N_STEPS = 20_480


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def preflight(seed: int):
    # Preserve frozen source and 5-seed B reference recipe; fail CLOSED.
    if SPLITS != {"train": [0, 500], "validation": [1000, 50],
                   "test_reserved": [2000, 100]}:
        raise RuntimeError("Scenario splits changed; refusing training")
    assert REFERENCE_ACTUAL_STEPS == 2_007_040, "Frozen B budget changed"
    assert B_PPO_REFERENCE["n_steps"] == N_STEPS
    assert B_PPO_REFERENCE["batch_size"] == 256
    assert B_PPO_REFERENCE["n_epochs"] == 10
    frozen = PROJECT_ROOT / "frozen" / "agent_b_lane12_v1" / "active_refined_source"
    checks = {}
    for name in ("agent_b_env.py", "lane_state_dropout.py"):
        live = PROJECT_ROOT / "agent_b" / name
        locked = frozen / name
        if not live.is_file() or not locked.is_file():
            raise FileNotFoundError(f"Missing frozen source comparison for {name}")
        if sha256(live) != sha256(locked):
            raise RuntimeError(f"Frozen source drift: {name}")
        checks[name] = sha256(live)
    versions = {name: pkgmeta.version(name) for name in
                ("stable-baselines3", "sb3-contrib", "metadrive-simulator",
                 "gymnasium", "torch", "numpy")}
    if versions["stable-baselines3"] != "2.5.0" or versions["sb3-contrib"] != "2.5.0":
        raise RuntimeError(f"Unexpected PPO dependencies: {versions}")
    source_files = (
        "agent_random/train_random.py", "agent_random/random_dropout.py",
        "agent_random/evaluate_random.py", "agent_random/test_random_dropout.py",
        "agent_c/agent_c_config.py", "agent_c/agent_c_env.py",
        "agent_b/agent_b_env.py", "agent_b/lane_state_dropout.py",
    )
    for name in source_files:
        if not (PROJECT_ROOT / name).is_file():
            raise FileNotFoundError(f"Missing required project file: {name}")
    b_run = (PROJECT_ROOT / "frozen" / "agent_b_lane12_v1" / "runs"
             / f"b_lane12_burst3_p30_2m_s{seed}" / "run.json")
    if not b_run.is_file():
        raise FileNotFoundError(f"Frozen B reference absent: {b_run}")
    ref = json.loads(b_run.read_text(encoding="utf-8"))
    if (ref.get("status") != "complete" or ref.get("seed") != seed
            or ref.get("actual_steps") != REFERENCE_ACTUAL_STEPS):
        raise RuntimeError(f"Frozen B run metadata does not match seed {seed}")
    return checks, versions, source_files, b_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=["B", "C"])
    parser.add_argument("--seed", type=int, default=0, choices=range(5))
    parser.add_argument("--steps", type=int, default=2_000_000,
                        help="requested env steps; PPO rounds up to rollout multiple")
    parser.add_argument("--run", help="unique run name (required unless --preflight)")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.steps < N_STEPS:
        parser.error(f"--steps must be at least {N_STEPS}")
    if not args.preflight and (not args.run or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,99}", args.run)):
        parser.error("--run is required and must contain only letters/digits/-/_")

    source_hashes, versions, source_files, b_run = preflight(args.seed)
    ppo = deepcopy(B_PPO_REFERENCE)
    if args.algorithm == "C":
        ppo["policy_kwargs"].update({
            "lstm_hidden_size": 64, "n_lstm_layers": 1,
            "shared_lstm": False, "enable_critic_lstm": True,
        })
    model_class = PPO if args.algorithm == "B" else RecurrentPPO
    policy = "MlpPolicy" if args.algorithm == "B" else "MlpLstmPolicy"

    if args.preflight:
        print(f"PREFLIGHT PASS | algo={args.algorithm} seed={args.seed} "
              f"dropout=30% burst=3 indices=[1,2] "
              f"replacement=U[0,1) once/burst | PPO epochs=10 "
              f"rollout={N_STEPS} | training split=0..499 "
              f"test split RESERVED 2000..2099", flush=True)
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    run = RESULTS / args.run
    if run.exists():
        raise FileExistsError(f"Run exists, never overwriting: {run}")
    run.mkdir(parents=False, exist_ok=False)
    ckpt = run / "checkpoints"
    ckpt.mkdir()
    src = run / "source"
    src.mkdir()
    for rel in source_files:
        file_path = PROJECT_ROOT / rel
        shutil.copy2(file_path, src / file_path.name)
    shutil.copy2(b_run, src / "frozen_B_reference_run.json")

    md = {
        "status": "initializing", "kind": "random_per_outage_BC_training",
        "algorithm": "PPO" if args.algorithm == "B" else "RecurrentPPO",
        "agent": args.algorithm, "policy": policy, "training_seed": args.seed,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "requested_steps": args.steps, "n_steps": N_STEPS,
        "reference_actual_steps": REFERENCE_ACTUAL_STEPS,
        "environment": "AgentCTrainingEnv(AgentBMetaDriveEnv) for BOTH algorithms",
        "env_overrides": deepcopy(ENV_CONFIG), "splits": deepcopy(SPLITS),
        "ppo": ppo, "device": "cpu", "versions": versions,
        "dropout": {"indices": [1, 2], "target_fraction": 0.30,
                    "burst_length_decisions": 3,
                    "schedule_seed": DROPOUT_SEED_BASE + args.seed,
                    "replacement": "uniform_0_1_once_per_outage",
                    "replacement_rng_seed": REPLACEMENT_SEED_BASE + args.seed},
        "frozen_source_hashes": source_hashes,
        "frozen_B_run_json_sha256": sha256(b_run),
        "source_sha256": {rel: sha256(PROJECT_ROOT / rel) for rel in source_files},
        "note": "Same dropout schedule as frozen B/C; only replacement changes. "
                "Agent B baseline originally used ReproducibleMetaDriveEnv "
                "with optional shaping zero, whereas this new matched B/C pair "
                "uses the identical AgentCTrainingEnv base.",
    }
    save_json(run / "run.json", md)
    model, env, mask_env = None, None, None
    started = time.perf_counter()
    try:
        base = AgentCTrainingEnv(environment_config("train"), training_seed=args.seed)
        mask_env = UniformOutageDropout(
            base, target_fraction=0.30, burst_length=3,
            rng_seed=DROPOUT_SEED_BASE + args.seed,
            replacement_rng_seed=REPLACEMENT_SEED_BASE + args.seed,
        )
        if mask_env.observation_space.shape != (275,) or mask_env.action_space.shape != (2,):
            raise RuntimeError("Unexpected MetaDrive observation/action shape")
        env = Monitor(mask_env, filename=str(run / "train.monitor.csv"))
        md["effective_env_config"] = dict(base.config)
        model = model_class(policy, env, seed=args.seed, device="cpu", verbose=0, **ppo)
        md["parameter_count"] = sum(p.numel() for p in model.policy.parameters())
        model.set_logger(configure(str(run / "logs"), ["stdout", "csv"]))
        model.save(str(ckpt / "untrained"))
        md["status"] = "training"
        save_json(run / "run.json", md)
        print(f"START {args.algorithm} | run={args.run} | seed={args.seed} | "
              f"requested_steps={args.steps} | U[0,1) once per outage | "
              f"params={md['parameter_count']:,}", flush=True)
        model.learn(total_timesteps=args.steps, callback=CheckpointCallback(
            save_freq=N_STEPS, save_path=str(ckpt),
            name_prefix="agent_b" if args.algorithm == "B" else "agent_c"),
            log_interval=5)
        model.save(str(ckpt / "final"))
        md["status"] = "complete"
    except KeyboardInterrupt:
        md["status"] = "interrupted"
        if model is not None:
            model.save(str(ckpt / "interrupted"))
    except Exception:
        md["status"] = "failed"
        md["error"] = traceback.format_exc()
        raise
    finally:
        md["actual_steps"] = int(model.num_timesteps) if model is not None else 0
        md["elapsed_seconds"] = time.perf_counter() - started
        md["dropout_observed"] = mask_env.statistics() if mask_env else None
        save_json(run / "run.json", md)
        if env:
            env.close()
        elif mask_env:
            mask_env.close()
        print(f"END {args.algorithm} run={args.run} status={md['status']} "
              f"steps={md['actual_steps']} elapsed={md['elapsed_seconds']:.0f}s",
              flush=True)
    if md["status"] != "complete":
        raise SystemExit(130)


if __name__ == "__main__":
    main()
