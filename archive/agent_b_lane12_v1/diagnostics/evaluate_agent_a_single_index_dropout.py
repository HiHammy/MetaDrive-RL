"""Evaluate immutable frozen Agent A checkpoints with paired lane-state dropout.

Validation only: scenarios 1000-1049. Reserved final-test scenarios 2000-2099
are intentionally inaccessible through this script.

The evaluator never writes inside frozen/ or agent_a/. Each evaluation gets a
new timestamped folder under results/agent_b/lane_state_a_eval/.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
FROZEN_A_ROOT = REPO_ROOT / "frozen" / "agent_a_v1"
FROZEN_RUNS = FROZEN_A_ROOT / "runs"
RESULTS_ROOT = REPO_ROOT / "results" / "agent_b" / "lane_state_a_eval"
LANE_DROPOUT_FILE = SCRIPT_DIR / "lane_state_dropout.py"

# Allow importing the sibling lane-state wrapper when this file is run directly.
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lane_state_dropout import LaneStateBurstDropout


EXPECTED_VALIDATION = [1000, 50]
EXPECTED_RESERVED_TEST = [2000, 100]
EXPECTED_CLEAN_SUCCESS = {
    0: 0.58,
    1: 0.58,
    2: 0.58,
    3: 0.54,
    4: 0.68,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_python_module(path: Path, module_name: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locate_checkpoint(run_dir: Path) -> Path:
    """Support the frozen package layout without guessing silently."""
    candidates = [
        run_dir / "final.zip",
        run_dir / "checkpoints" / "final.zip",
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise RuntimeError(
            f"Expected exactly one frozen final checkpoint in {run_dir}; "
            f"found: {found}"
        )
    return found[0]


def read_hash_manifest(path: Path) -> str:
    """The frozen Agent A hash manifest is known to be UTF-16 in this package."""
    raw = path.read_bytes()
    for encoding in ("utf-16", "utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise RuntimeError(f"Could not decode hash manifest: {path}")


def verify_frozen_hash(checkpoint: Path, run_name: str) -> str:
    manifest = FROZEN_A_ROOT / "model_sha256.txt"
    if not manifest.is_file():
        raise FileNotFoundError(f"Frozen Agent A hash manifest not found: {manifest}")

    digest = sha256(checkpoint)
    lines = read_hash_manifest(manifest).splitlines()
    matches = [line for line in lines if digest.lower() in line.lower()]

    if not matches:
        raise RuntimeError(
            f"Frozen checkpoint hash is not present in model_sha256.txt: {checkpoint}\n"
            f"SHA-256: {digest}"
        )

    # A digest should map to one frozen model. Also require the expected run name
    # when the manifest line includes paths/names.
    if len(matches) != 1:
        raise RuntimeError(f"Frozen hash matched multiple manifest lines: {matches}")
    if run_name.lower() not in matches[0].lower():
        raise RuntimeError(
            "Frozen hash matched the manifest, but not the requested run name.\n"
            f"Requested: {run_name}\nManifest line: {matches[0]}"
        )

    return digest


def safe_float_label(value: float) -> str:
    if value < 0:
        prefix = "neg"
        value = abs(value)
    else:
        prefix = ""
    text = f"{value:g}".replace(".", "p")
    return prefix + text


def preflight(seed: int, metadata: dict, checkpoint: Path, config: dict, cfg_module):
    run_name = f"a_whitefix_clean_2m_s{seed}"

    if metadata.get("status") != "complete":
        raise RuntimeError(
            f"Frozen run is not marked complete: {metadata.get('status')}"
        )

    splits = metadata.get("splits", {})
    if splits.get("validation") != EXPECTED_VALIDATION:
        raise RuntimeError(
            f"Unexpected frozen validation split: {splits.get('validation')}"
        )
    if splits.get("test_reserved") != EXPECTED_RESERVED_TEST:
        raise RuntimeError(
            f"Unexpected frozen reserved-test split: {splits.get('test_reserved')}"
        )

    # Validation must remain strictly below the reserved final-test range.
    validation_start, validation_count = splits["validation"]
    if validation_start + validation_count > EXPECTED_RESERVED_TEST[0]:
        raise RuntimeError("Validation range overlaps reserved final-test scenarios")

    # The frozen effective configuration must carry the final 30 km/h cap.
    try:
        max_speed = config["agent_configs"]["default_agent"]["max_speed_km_h"]
    except KeyError as exc:
        raise RuntimeError("Could not find max_speed_km_h in frozen environment config") from exc
    if float(max_speed) != 30.0:
        raise RuntimeError(f"Expected frozen Agent A max speed 30 km/h, got {max_speed}")

    current = cfg_module.versions()
    saved_packages = metadata.get("versions", {}).get("packages", {})
    for package, saved in saved_packages.items():
        current_version = current["packages"].get(package)
        if current_version is None:
            raise RuntimeError(f"Required package missing from current environment: {package}")
        # CPU/CUDA local wheel suffixes may differ; compare base package version.
        if current_version.split("+")[0] != str(saved).split("+")[0]:
            raise RuntimeError(
                f"{package} version mismatch: saved {saved}, current {current_version}"
            )

    digest = verify_frozen_hash(checkpoint, run_name)

    return {
        "run_name": run_name,
        "checkpoint_sha256": digest,
        "current_versions": current,
        "max_speed_km_h": float(max_speed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, required=True, choices=range(5),
        help="Frozen Agent A training seed (0-4)",
    )
    parser.add_argument(
        "--episodes", type=int, default=2,
        help="First N validation scenarios from 1000 onward (max 50)",
    )
    parser.add_argument(
        "--dropout-fraction", type=float, default=0.0,
        help="Target fraction of policy decisions with indices 1 and 2 missing",
    )
    parser.add_argument(
        "--dropout-burst", type=int, default=3,
        help="Outage length in consecutive policy decisions",
    )
    parser.add_argument(
        "--mask-index", type=int, required=True, choices=(1, 2),
        help="Diagnostic only: mask exactly one lane-state index",
    )
    parser.add_argument(
        "--mask-value", type=float, required=True,
        help="Replacement value for observation indices 1 and 2",
    )
    parser.add_argument(
        "--dropout-seed-base", type=int, default=2000033,
        help="Independent evaluation dropout seed base; scenario seed is added",
    )
    parser.add_argument(
        "--batch-tag", default="manual",
        help="Short label included in the output folder name",
    )
    parser.add_argument(
        "--preflight-only", action="store_true",
        help="Verify frozen provenance/configuration and exit before MetaDrive evaluation",
    )
    args = parser.parse_args()

    if not 1 <= args.episodes <= 50:
        parser.error("--episodes must be between 1 and 50")
    if not 0.0 <= args.dropout_fraction <= 1.0:
        parser.error("--dropout-fraction must be between 0 and 1")
    if args.dropout_burst < 1:
        parser.error("--dropout-burst must be at least 1")
    if args.dropout_seed_base < 0:
        parser.error("--dropout-seed-base must be nonnegative")
    if not args.batch_tag or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in args.batch_tag
    ):
        parser.error("--batch-tag may contain only letters, numbers, '_' and '-'")

    # For this encoding pilot we intentionally constrain the candidate encodings.
    # Widen this only after making a deliberate experimental decision.
    if args.mask_value not in (-1.0, 0.0, 0.5):
        parser.error("For the encoding pilot, --mask-value must be -1.0, 0.0, or 0.5")

    if not LANE_DROPOUT_FILE.is_file():
        raise FileNotFoundError(
            f"Expected refined dropout wrapper beside this evaluator: {LANE_DROPOUT_FILE}"
        )

    run_name = f"a_whitefix_clean_2m_s{args.seed}"
    run_dir = FROZEN_RUNS / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Frozen Agent A run not found: {run_dir}")

    metadata = load_json(run_dir / "run.json")
    checkpoint = locate_checkpoint(run_dir)

    frozen_source = run_dir / "source"
    frozen_config_path = frozen_source / "agent_a_config.py"
    frozen_env_path = frozen_source / "agent_a_env.py"

    cfg = load_python_module(
        frozen_config_path,
        f"frozen_agent_a_config_s{args.seed}",
    )
    env_mod = load_python_module(
        frozen_env_path,
        f"frozen_agent_a_env_s{args.seed}",
    )

    config = cfg.environment_config(
        "validation",
        base=metadata["env_overrides"],
        splits=metadata["splits"],
    )

    preflight_info = preflight(
        args.seed, metadata, checkpoint, config, cfg
    )

    print("PASS: frozen Agent A preflight")
    print(f"      run = {run_name}")
    print(f"      checkpoint SHA-256 = {preflight_info['checkpoint_sha256']}")
    print("      validation = 1000-1049")
    print("      reserved final test = 2000-2099 (inaccessible)")
    print("      max speed = 30 km/h")

    if args.preflight_only:
        return

    from stable_baselines3 import PPO

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    mask_label = safe_float_label(args.mask_value)
    fraction_label = round(args.dropout_fraction * 100)
    label = (
        f"{args.batch_tag}_{run_name}_lane12_p{fraction_label:03d}_"
        f"b{args.dropout_burst}_m{mask_label}_{stamp}"
    )

    output = RESULTS_ROOT / label
    output.mkdir(parents=True, exist_ok=False)

    # Preserve exactly what this evaluation executed/depended on.
    shutil.copy2(Path(__file__).resolve(), output / Path(__file__).name)
    shutil.copy2(LANE_DROPOUT_FILE, output / "lane_state_dropout.py")
    shutil.copy2(frozen_config_path, output / "frozen_agent_a_config.py")
    shutil.copy2(frozen_env_path, output / "frozen_agent_a_env.py")
    shutil.copy2(run_dir / "run.json", output / "frozen_run.json")

    record = {
        "kind": "frozen_agent_a_lane_state_dropout_evaluation",
        "frozen_agent_a_seed": args.seed,
        "frozen_run": run_name,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": preflight_info["checkpoint_sha256"],
        "split": "validation",
        "scenario_seeds": list(range(1000, 1000 + args.episodes)),
        "deterministic_policy": True,
        "device": "cpu",
        "versions": preflight_info["current_versions"],
        "env_config": config,
        "lane_state_dropout": {
            "type": "single_lane_state_constant_ablation",
            "masked_indices": [args.mask_index],
            "index_1_semantics": "normalized right road-boundary distance",
            "index_2_semantics": "normalized heading difference to current reference lane",
            "mask_value": args.mask_value,
            "target_decision_fraction": args.dropout_fraction,
            "burst_length_decisions": args.dropout_burst,
            "per_scenario_rng_seed_rule": "dropout_seed_base + scenario_seed",
            "dropout_seed_base": args.dropout_seed_base,
            "actual_policy_decisions": None,
            "actual_masked_decisions": None,
            "actual_masked_fraction": None,
        },
        "reserved_final_test_used": False,
        "status": "started",
    }
    cfg.write_json(output / "evaluation.json", record)

    base_env = env_mod.AgentAMetaDriveEnv(config)
    # Diagnostic only: override the finalized paired mask without
    # modifying lane_state_dropout.py.
    LaneStateBurstDropout.MASK_INDICES = (args.mask_index,)

    env = LaneStateBurstDropout(
        base_env,
        target_fraction=args.dropout_fraction,
        burst_length=args.dropout_burst,
        rng_seed=args.dropout_seed_base,
        mask_value=args.mask_value,
    )

    rows = []
    try:
        cfg.validate_spaces(env)

        # Policy only. Do not bind the saved PPO model to the wrapper because
        # -1.0 deliberately expands the evaluation observation-space bounds.
        model = PPO.load(str(checkpoint), device="cpu")
        predict = lambda obs: model.predict(obs, deterministic=True)[0]

        with (output / "episodes.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = None

            for scenario_seed in range(1000, 1000 + args.episodes):
                # Reinitialize the independent corruption stream per scenario,
                # so earlier episode lengths cannot shift later mask schedules.
                this_rng_seed = args.dropout_seed_base + scenario_seed
                env.rng = np.random.default_rng(this_rng_seed)
                env.rng_seed = this_rng_seed

                before = env.statistics()
                row = cfg.episode(
                    env,
                    predict,
                    scenario_seed,
                    config["horizon"],
                )
                after = env.statistics()

                policy_decisions = (
                    after["actual_policy_decisions"]
                    - before["actual_policy_decisions"]
                )
                masked_decisions = (
                    after["actual_masked_decisions"]
                    - before["actual_masked_decisions"]
                )

                row.update({
                    "dropout_rng_seed": this_rng_seed,
                    "policy_decisions": policy_decisions,
                    "masked_decisions": masked_decisions,
                    "masked_fraction": (
                        masked_decisions / policy_decisions
                        if policy_decisions else 0.0
                    ),
                    "mask_value": args.mask_value,
                })

                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()

                writer.writerow(row)
                handle.flush()
                rows.append(row)

                print(
                    f"Seed {scenario_seed}: "
                    f"success={row['success']} "
                    f"collision={row['any_collision']} "
                    f"offroad={row['out_of_road']} "
                    f"route={row['route_completion']:.1%} "
                    f"reward={row['episode_reward']:.2f} "
                    f"dropout={row['masked_fraction']:.1%} "
                    f"({masked_decisions}/{policy_decisions})",
                    flush=True,
                )
    finally:
        env.close()

    summary = cfg.summarize(rows)
    total_masked = sum(row["masked_decisions"] for row in rows)
    total_decisions = sum(row["policy_decisions"] for row in rows)

    summary["lane_state_dropout"] = {
        "masked_indices": [args.mask_index],
        "mask_value": args.mask_value,
        "target_decision_fraction": args.dropout_fraction,
        "actual_masked_decisions": total_masked,
        "actual_policy_decisions": total_decisions,
        "actual_masked_fraction": (
            total_masked / total_decisions if total_decisions else 0.0
        ),
        "burst_length_decisions": args.dropout_burst,
        "dropout_seed_base": args.dropout_seed_base,
    }

    # When a full clean 50-scenario evaluation is requested, compare against
    # the frozen published per-seed success rate as an explicit parity check.
    if args.dropout_fraction == 0.0 and args.episodes == 50:
        expected = EXPECTED_CLEAN_SUCCESS[args.seed]
        actual = summary["success_rate"]
        summary["clean_reference_check"] = {
            "expected_success_rate": expected,
            "actual_success_rate": actual,
            "exact_match": abs(actual - expected) < 1e-12,
        }
        if abs(actual - expected) >= 1e-12:
            raise RuntimeError(
                "Full clean evaluation did not reproduce the frozen Agent A "
                f"success rate for seed {args.seed}: expected {expected:.1%}, "
                f"got {actual:.1%}. Do not continue the dropout pilot until "
                "the mismatch is explained."
            )

    cfg.write_json(output / "summary.json", summary)

    record["status"] = "complete"
    record["lane_state_dropout"].update(summary["lane_state_dropout"])
    if "clean_reference_check" in summary:
        record["clean_reference_check"] = summary["clean_reference_check"]
    cfg.write_json(output / "evaluation.json", record)

    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(f"Validation saved: {output}", flush=True)


if __name__ == "__main__":
    main()
