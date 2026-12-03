"""No-overwrite, validation-only, five-at-a-time exploratory B/C expansion.

Invocation from the MetaDriveRL project root, using the existing .venv Python:
    python -m exp20v3.controller --check
    python -m exp20v3.controller --run
    python -m exp20v3.controller --status

No existing model, source file, frozen reference, or evaluation is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "results" / "exp20_queue_v3"
STATE = QUEUE / "state.json"
LOCK = QUEUE / "queue.running.lock"
SEEDS = tuple(range(5, 20))
STEPS = 2_007_040
B_NAME = "b_lane12_burst3_p30_2m_s{}"
C_NAME = "c_lane12_lstm64_burst3_p30_2m_s{}"
B_BASE = ROOT / "frozen" / "agent_b_lane12_v1"
FROZEN_B_SOURCE = B_BASE / "active_refined_source"
B_SOURCE = ROOT / "agent_b"
C_SOURCE = ROOT / "agent_c"
B_RESULTS = ROOT / "results" / "agent_b"
C_RESULTS = ROOT / "results" / "agent_c"


def load_json(p: Path):
    with p.open("r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json_atomic(p: Path, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".temp." + str(os.getpid()))
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(p)


def sha(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def b_baseline():
    return load_json(B_BASE / "runs" / B_NAME.format(0) / "run.json")


def c_baseline():
    return load_json(C_RESULTS / C_NAME.format(0) / "run.json")


def run_folder(agent: str, seed: int):
    return (B_RESULTS / B_NAME.format(seed)) if agent == "B" else (C_RESULTS / C_NAME.format(seed))


def train_verified(agent: str, seed: int, *, missing_ok=False):
    directory = run_folder(agent, seed)
    if not directory.exists():
        return False if missing_ok else require(False, f"Missing training directory: {directory}")
    require(directory.is_dir(), f"Not a directory: {directory}")
    metadata_path = directory / "run.json"
    require(metadata_path.is_file(), f"Existing incomplete/unverifiable run (missing run.json); never overwrite: {directory}")
    md = load_json(metadata_path)
    require(md.get("status") == "complete", f"Existing run not complete; will not overwrite/resume automatically: {directory} status={md.get('status')}")
    require(md.get("actual_steps") == STEPS, f"Wrong actual training steps for {directory}")
    require((directory / "checkpoints" / "final.zip").is_file(), f"Missing final.zip for {directory}")
    b0 = b_baseline()
    if agent == "B":
        require(md.get("seed") == seed, f"B seed mismatch: {directory}")
        for key in ("env_overrides", "splits", "ppo"):
            require(md.get(key) == b0.get(key), f"B {key} drift: {directory}")
        drop = md.get("lane_state_dropout", {})
        require(drop.get("type") == "paired_lane_state_burst", f"B dropout type mismatch: {directory}")
        require(drop.get("masked_indices") == [1, 2], f"B masked indices mismatch: {directory}")
        require(drop.get("mask_value") == 0.5 and drop.get("target_decision_fraction") == 0.30 and drop.get("burst_length_decisions") == 3, f"B dropout recipe mismatch: {directory}")
        require(drop.get("independent_rng_seed") == 1_000_033 + seed, f"B dropout RNG seed mismatch: {directory}")
        observed = drop.get("actual_masked_fraction")
    else:
        require(md.get("kind") == "agent_c_recurrent_ppo_lane12_v1", f"C run kind mismatch: {directory}")
        require(md.get("training_seed") == seed, f"C training seed mismatch: {directory}")
        require(md.get("policy") == "MlpLstmPolicy" and md.get("algorithm") == "RecurrentPPO", f"C algorithm mismatch: {directory}")
        c0 = c_baseline()
        for key in ("env_overrides", "splits", "effective_ppo"):
            require(md.get(key) == c0.get(key), f"C {key} drift: {directory}")
        drop = md.get("lane_state_dropout", {})
        require(drop.get("indices") == [1, 2] and drop.get("mask_value") == 0.5 and drop.get("target_fraction") == 0.30 and drop.get("burst_length") == 3, f"C dropout recipe mismatch: {directory}")
        require(md.get("dropout_seed") == 1_000_033 + seed, f"C dropout RNG seed mismatch: {directory}")
        require(md.get("expanded_study") == "exploratory_20seed_extension", f"C missing expanded-study provenance: {directory}")
        require(md.get("B_reference_sha256") == sha(run_folder("B", seed) / "run.json"), f"C reference B hash mismatch: {directory}")
        observed = md.get("dropout_observed", {}).get("actual_masked_fraction")
    require(observed is not None and abs(float(observed) - 0.30) <= 0.03, f"Observed dropout fraction invalid in {directory}: {observed}")
    return True


def find_validation(agent: str, seed: int):
    directory = run_folder(agent, seed) / "evaluation_lane_state"
    if not directory.is_dir():
        return None
    for sub in sorted(directory.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("final_lane12_p030_b3_m0p5_"):
            continue
        meta = sub / "evaluation.json"
        summary = sub / "summary.json"
        episode_file = sub / "episodes.csv"
        if not (meta.is_file() and summary.is_file() and episode_file.is_file()):
            continue
        try:
            m, s = load_json(meta), load_json(summary)
            if m.get("status") != "complete" or s.get("episodes") != 50:
                continue
            ld = m.get("lane_state_dropout", {})
            if abs(float(ld.get("target_decision_fraction", -99)) - 0.30) > 1e-9:
                continue
            if m.get("checkpoint", "final") not in ("final", str(run_folder(agent, seed) / "checkpoints" / "final.zip")):
                # B uses checkpoint basename; C stores path. Keep both allowed.
                if Path(str(m.get("checkpoint", ""))).name != "final.zip":
                    continue
            return sub
        except (ValueError, KeyError, TypeError):
            pass
    return None


def preflight():
    require(platform.system() == "Windows", "Queue is intended for the user's Windows MetaDriveRL installation")
    require((ROOT / ".venv" / "Scripts" / "python.exe").is_file(), "Existing Windows .venv Python missing")
    for name in ("train_agent_b_lane_state.py", "agent_b_config.py", "agent_b_env.py", "lane_state_dropout.py", "evaluate_agent_b_lane_state.py"):
        active = B_SOURCE / name
        frozen = FROZEN_B_SOURCE / name
        require(active.is_file() and frozen.is_file(), f"B source/frozen reference missing: {name}")
        require(sha(active) == sha(frozen), f"B code differs from the original frozen experiment; DO NOT proceed: {name}")
    for seed in (0, 1):
        for name in ("train_agent_c.py", "agent_c_config.py", "agent_c_env.py"):
            active = C_SOURCE / name
            original = C_RESULTS / C_NAME.format(seed) / "source" / name
            require(active.is_file() and original.is_file(), f"Missing original Agent C source snapshot: {original}")
            require(sha(active) == sha(original), f"Agent C original source drift: {name}, seed {seed}; DO NOT proceed")
    for name in ("evaluate_agent_c.py",):
        require((C_SOURCE / name).is_file(), f"C evaluator missing: {name}")
    require((ROOT / "exp20v3" / "train_b_extension.py").is_file(), "B expansion trainer missing")
    require((ROOT / "exp20v3" / "train_c_extension.py").is_file(), "C expansion trainer missing")
    # Fail closed if either expansion source changed after package verification.
    from exp20v3 import package_integrity
    package_integrity.verify(ROOT / "exp20v3", B_SOURCE / "train_agent_b_lane_state.py")
    baseline_b, baseline_c = b_baseline(), c_baseline()
    require(baseline_b.get("status") == baseline_c.get("status") == "complete", "Original B0 or C0 incomplete")
    require(baseline_c.get("actual_steps") == baseline_b.get("actual_steps") == STEPS, "Original step budget differs")
    require(baseline_c.get("env_overrides") == baseline_b.get("env_overrides") and baseline_c.get("splits") == baseline_b.get("splits"), "Original B/C shared task differs")
    # A successful source-hash check is not a sufficient launch check.
    # Import each *real trainer entrypoint* through the same invocation form
    # the worker uses; --help exits before training or creating run directories.
    # This catches import name collisions (e.g. a local queue.py shadowing
    # Python's standard-library queue, which PyTorch needs).
    require(not (ROOT / "exp20v3" / "queue.py").exists(),
            "Unsafe queue.py filename in exp20v3 shadows stdlib queue")
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    smoke_cases = (
        ("B", [py, str(ROOT / "exp20v3" / "train_b_extension.py"), "--help"], B_SOURCE),
        ("C", [py, "-m", "exp20v3.train_c_extension", "--help"], ROOT),
    )
    for label, cmd, cwd in smoke_cases:
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        result = subprocess.run(cmd, cwd=str(cwd), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, errors="replace", timeout=120)
        require(result.returncode == 0 and "usage:" in result.stdout.lower(),
                f"{label} trainer import/CLI smoke test FAILED (exit={result.returncode}).\n"
                f"stdout tail: {result.stdout[-2000:]}\n"
                f"stderr tail: {result.stderr[-5000:]}")
    # The two trainer imports have passed before any five-process batch launches.
    # Fail before a multi-day queue if the installed library environment has drifted.
    for name, saved in baseline_c.get("versions", {}).items():
        installed = importlib.metadata.version(name)
        require(installed == saved, f"Python package version drift for {name}: original C={saved}, installed={installed}; stop and inspect before training")
    for name, saved in baseline_b.get("versions", {}).get("packages", {}).items():
        installed = importlib.metadata.version(name)
        require(installed == saved, f"Python package version drift for {name}: original B={saved}, installed={installed}; stop and inspect before training")
    for seed in SEEDS:
        for agent in ("B", "C"):
            if run_folder(agent, seed).exists():
                train_verified(agent, seed)
    return {
        "mode": "frozen_0p5_lane12_30pct_3decision_bursts",
        "seeds": [5, 19],
        "concurrency": 5,
        "requested_B_runs": sum(not run_folder("B", s).exists() for s in SEEDS),
        "requested_C_runs": sum(not run_folder("C", s).exists() for s in SEEDS),
        "original_B_source_sha256": {n: sha(B_SOURCE / n) for n in ("train_agent_b_lane_state.py", "agent_b_config.py", "agent_b_env.py", "lane_state_dropout.py")},
        "original_C_source_sha256": {n: sha(C_SOURCE / n) for n in ("train_agent_c.py", "agent_c_config.py", "agent_c_env.py")},
        "B_extension_sha256": sha(ROOT / "exp20v3" / "train_b_extension.py"),
        "C_extension_sha256": sha(ROOT / "exp20v3" / "train_c_extension.py"),
    }


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def report(event, **values):
    QUEUE.mkdir(parents=True, exist_ok=True)
    record = {"at_utc": timestamp(), "event": event, **values}
    with (QUEUE / "events.jsonl").open("a", encoding="utf8") as out:
        out.write(json.dumps(record) + "\n")
    print(f"[{record['at_utc']}] {event}", values, flush=True)
    save_json_atomic(STATE, record)


def command(agent: str, seed: int, phase: str):
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    name = B_NAME.format(seed) if agent == "B" else C_NAME.format(seed)
    if phase == "train":
        if agent == "B":
            return [py, "-u", str(ROOT / "exp20v3" / "train_b_extension.py"), "--run", name, "--seed", str(seed), "--steps", "2000000", "--lane-dropout-fraction", "0.30", "--lane-dropout-burst", "3", "--lane-mask-value", "0.5"], B_SOURCE
        return [py, "-u", "-m", "exp20v3.train_c_extension", "--run", name, "--seed", str(seed), "--steps", str(STEPS), "--n-steps", "20480", "--batch-size", "256", "--n-epochs", "10", "--milestone-steps", "20480"], ROOT
    if agent == "B":
        return [py, "-u", "evaluate_agent_b_lane_state.py", "--run", name, "--checkpoint", "final", "--episodes", "50", "--dropout-fraction", "0.30"], B_SOURCE
    return [py, "-u", "-m", "agent_c.evaluate_agent_c", "--run", name, "--checkpoint", "final", "--episodes", "50", "--dropout-fraction", "0.30"], ROOT


def run_batch(agent: str, seeds, phase: str):
    # All five training processes start before any are awaited; validation runs sequentially.
    pending = []
    for seed in seeds:
        if phase == "train":
            if train_verified(agent, seed, missing_ok=True):
                report("skip-verified-complete-training", agent=agent, seed=seed)
                continue
            if agent == "C":
                require(train_verified("B", seed), f"Cannot train C{seed} until matching B{seed} is complete")
        else:
            require(train_verified(agent, seed), f"Cannot validate incomplete {agent}{seed}")
            found = find_validation(agent, seed)
            if found:
                report("skip-existing-validation", agent=agent, seed=seed, path=str(found))
                continue
        cmd, workdir = command(agent, seed, phase)
        run_dir = QUEUE / f"{phase}_{agent.lower()}_s{seed}"
        require(not run_dir.exists(), f"Existing queue log directory; refusing to overwrite: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "command.json").write_text(json.dumps({"cmd": cmd[1:], "cwd": str(workdir), "when": timestamp()}, indent=2), encoding="utf-8")
        stdout_path, stderr_path = run_dir / "stdout.log", run_dir / "stderr.log"
        environment = os.environ.copy()
        environment.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"})
        try:
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                proc = subprocess.Popen(cmd, cwd=str(workdir), stdout=out, stderr=err, env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            # Preserve the run_dir and diagnostic logs even on launch failure.
            for pseed, p in pending:
                p.wait()
            raise
        pending.append((seed, proc))
        report("started", agent=agent, phase=phase, seed=seed, pid=proc.pid, log=str(stdout_path))
        if phase == "validate":
            break  # one validation process at a time for deterministic resource usage
    if not pending:
        return
    failures = []
    for seed, proc in pending:
        returncode = proc.wait()
        report("finished-process", agent=agent, phase=phase, seed=seed, exit_code=returncode)
        if returncode != 0:
            failures.append(f"{agent} seed {seed} {phase}: exit code {returncode}")
            continue
        try:
            if phase == "train":
                require(train_verified(agent, seed), "Train verification failed")
            else:
                require(find_validation(agent, seed) is not None, "Evaluation verification failed")
            report("verified", agent=agent, phase=phase, seed=seed)
        except Exception as e:
            failures.append(f"{agent} seed {seed} {phase}: {e}")
    if failures:
        raise RuntimeError("; ".join(failures))


def execute():
    QUEUE.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"PID {os.getpid()} UTC {timestamp()}\n".encode())
    os.close(fd)
    try:
        plan = preflight()
        save_json_atomic(QUEUE / "manifest.json", {"created": timestamp(), "plan": plan})
        report("preflight-pass", plan=plan)
        for start in (5, 10, 15):
            seeds = tuple(range(start, start + 5))
            for agent in ("B", "C"):
                report("batch-start", agent=agent, seeds=list(seeds), five_in_parallel=True)
                run_batch(agent, seeds, "train")
                report("batch-trained", agent=agent, seeds=list(seeds))
                # Validation is after training so a failure in evaluation will not discard trained models.
                for seed in seeds:
                    run_batch(agent, (seed,), "validate")
                report("batch-validated", agent=agent, seeds=list(seeds))
        report("ALL-DONE", trained_seeds=list(SEEDS), note="Only exploratory extension; original five-seed primary results unchanged")
    except BaseException as e:
        report("STOPPED-ERROR", message=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        LOCK.unlink(missing_ok=True)


def show_status():
    if STATE.exists():
        print(json.dumps(load_json(STATE), indent=2))
    else:
        print("No queue started yet")
    print("Queue active lock:", LOCK.exists())
    if LOCK.exists():
        print(LOCK.read_text(encoding="utf8").strip())
    print("\nVerified completed jobs:")
    for agent in ("B", "C"):
        trained = []
        evaluated = []
        for s in SEEDS:
            try:
                if train_verified(agent, s, missing_ok=True):
                    trained.append(s)
                    if find_validation(agent, s) is not None:
                        evaluated.append(s)
            except Exception as e:
                print(f"{agent}{s} exists but NOT verified: {e}")
        print(f"{agent}: trained {len(trained)}/15 seeds={trained}; evaluated {len(evaluated)}/15 seeds={evaluated}")
    print("\nLogs:", QUEUE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(preflight(), indent=2))
        print("PREFLIGHT PASS: original frozen B/C code matches reference. No training started.")
    elif args.status:
        show_status()
    else:
        execute()

if __name__ == "__main__":
    main()
