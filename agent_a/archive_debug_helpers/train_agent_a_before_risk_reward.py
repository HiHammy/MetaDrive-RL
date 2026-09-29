"""Clean PPO training. New run folders prevent accidental checkpoint overwrites."""

import argparse
from copy import deepcopy
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from metadrive import MetaDriveEnv

from agent_a_config import (
    ROOT,
    SPLITS,
    ENV_CONFIG,
    PPO_CONFIG,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
)


class ReproducibleMetaDriveEnv(MetaDriveEnv):
    def __init__(self, config, training_seed):
        self._training_scenario_rng = np.random.RandomState(training_seed)
        super().__init__(config)

    def reset(self, seed=None):
        if seed is None:
            seed = int(
                self._training_scenario_rng.randint(
                    self.start_index,
                    self.start_index + self.num_scenarios,
                )
            )
        return super().reset(seed=seed)


def main():
    parser = argparse.ArgumentParser()

    # ------------------------------------------------------------------
    # BASIC RUN SETTINGS
    # ------------------------------------------------------------------
    parser.add_argument("--run", required=True)

    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PPO training seed, not a map seed.",
    )

    # ------------------------------------------------------------------
    # SCENARIO SPLITS
    # ------------------------------------------------------------------
    parser.add_argument(
        "--train-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional training split override: START COUNT.",
    )

    parser.add_argument(
        "--validation-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional validation split override: START COUNT.",
    )

    parser.add_argument(
        "--test-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional reserved-test split override: START COUNT.",
    )

    # ------------------------------------------------------------------
    # MAX VEHICLE SPEED
    # ------------------------------------------------------------------
    parser.add_argument(
        "--max-speed-kmh",
        type=float,
        default=None,
        help="Optional override for the default agent maximum speed in km/h.",
    )

    # ------------------------------------------------------------------
    # LEARNING RATE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optional override for PPO learning rate.",
    )

    # ------------------------------------------------------------------
    # N_STEPS
    # ------------------------------------------------------------------
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Optional override for PPO rollout length.",
    )

    # ------------------------------------------------------------------
    # NETWORK SIZE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--net-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for both actor and critic.",
    )

    # ------------------------------------------------------------------
    # ACTOR / CRITIC SIZE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--actor-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for the actor only.",
    )

    parser.add_argument(
        "--critic-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for the critic only.",
    )

    # ------------------------------------------------------------------
    # INITIAL ACTION STANDARD DEVIATION
    # ------------------------------------------------------------------
    parser.add_argument(
        "--log-std-init",
        type=float,
        default=None,
        help="Optional initial log standard deviation for continuous actions.",
    )

    # ------------------------------------------------------------------
    # gSDE EXPLORATION
    # ------------------------------------------------------------------
    parser.add_argument(
        "--use-sde",
        action="store_true",
        help="Enable generalized State Dependent Exploration (gSDE).",
    )

    parser.add_argument(
        "--sde-sample-freq",
        type=int,
        default=None,
        help="How often to resample gSDE exploration noise.",
    )

    args = parser.parse_args()

    if args.steps <= 0 or args.seed < 0:
        parser.error("steps must be positive; seed must be nonnegative")

    # ------------------------------------------------------------------
    # SCENARIO SPLITS
    # ------------------------------------------------------------------
    effective_splits = {
        name: list(values)
        for name, values in SPLITS.items()
    }

    split_overrides = {
        "train": args.train_split,
        "validation": args.validation_split,
        "test_reserved": args.test_split,
    }

    for split_name, override in split_overrides.items():
        if override is None:
            continue

        start, count = override

        if start < 0 or count <= 0:
            parser.error(
                f"{split_name} split START must be nonnegative "
                "and COUNT must be positive"
            )

        effective_splits[split_name] = [start, count]

    # Copy the baseline environment configuration so command-line experiments
    # do not modify the permanent configuration in agent_a_config.py.
    env_overrides = deepcopy(ENV_CONFIG)

    # ------------------------------------------------------------------
    # MAX VEHICLE SPEED
    # ------------------------------------------------------------------
    if args.max_speed_kmh is not None:
        if args.max_speed_kmh <= 0:
            parser.error("max-speed-kmh must be positive")

        try:
            env_overrides["agent_configs"]["default_agent"][
                "max_speed_km_h"
            ] = args.max_speed_kmh
        except KeyError as exc:
            raise RuntimeError(
                "Expected max speed at "
                "ENV_CONFIG['agent_configs']['default_agent']['max_speed_km_h']; "
                "refusing to guess a different configuration path."
            ) from exc

    # Copy the baseline PPO configuration so command-line experiments do not
    # modify the permanent configuration in agent_a_config.py.
    ppo_config = dict(PPO_CONFIG)

    # ------------------------------------------------------------------
    # LEARNING RATE
    # ------------------------------------------------------------------
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            parser.error("learning-rate must be positive")

        ppo_config["learning_rate"] = args.learning_rate

    # ------------------------------------------------------------------
    # N_STEPS
    # ------------------------------------------------------------------
    if args.n_steps is not None:
        if args.n_steps <= 1:
            parser.error("n-steps must be greater than 1")

        ppo_config["n_steps"] = args.n_steps

    # ------------------------------------------------------------------
    # NETWORK SIZE
    # ------------------------------------------------------------------
    if args.net_size is not None:
        if args.net_size <= 0:
            parser.error("net-size must be positive")

        # Copy policy_kwargs before modifying it so the baseline config
        # remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        policy_kwargs["net_arch"] = dict(
            pi=[args.net_size, args.net_size],
            vf=[args.net_size, args.net_size],
        )

        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # ACTOR / CRITIC SIZE
    # ------------------------------------------------------------------
    if args.actor_size is not None or args.critic_size is not None:
        if args.actor_size is not None and args.actor_size <= 0:
            parser.error("actor-size must be positive")

        if args.critic_size is not None and args.critic_size <= 0:
            parser.error("critic-size must be positive")

        # Copy policy_kwargs and net_arch before modifying them so the
        # baseline config remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        net_arch = dict(
            policy_kwargs.get(
                "net_arch",
                {
                    "pi": [64, 64],
                    "vf": [64, 64],
                },
            )
        )

        if args.actor_size is not None:
            net_arch["pi"] = [
                args.actor_size,
                args.actor_size,
            ]

        if args.critic_size is not None:
            net_arch["vf"] = [
                args.critic_size,
                args.critic_size,
            ]

        policy_kwargs["net_arch"] = net_arch
        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # INITIAL ACTION STANDARD DEVIATION
    # ------------------------------------------------------------------
    if args.log_std_init is not None:
        # Copy policy_kwargs before modifying it so the baseline config
        # remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        policy_kwargs["log_std_init"] = args.log_std_init

        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # gSDE EXPLORATION
    # ------------------------------------------------------------------
    if args.sde_sample_freq is not None and not args.use_sde:
        parser.error(
            "--sde-sample-freq requires --use-sde"
        )

    if args.use_sde:
        ppo_config["use_sde"] = True

        if args.sde_sample_freq is None:
            ppo_config["sde_sample_freq"] = 4
        else:
            if args.sde_sample_freq <= 0:
                parser.error(
                    "sde-sample-freq must be positive"
                )

            ppo_config["sde_sample_freq"] = (
                args.sde_sample_freq
            )

    # ------------------------------------------------------------------
    # IMPORT STABLE-BASELINES3
    # ------------------------------------------------------------------
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    # ------------------------------------------------------------------
    # CREATE RUN DIRECTORY
    # ------------------------------------------------------------------
    run = run_path(args.run)
    run.mkdir(parents=True, exist_ok=False)

    checkpoints = run / "checkpoints"
    checkpoints.mkdir()

    (run / "source").mkdir()

    # Preserve the exact source files used for this run.
    for name in (
        "agent_a_config.py",
        "train_agent_a.py",
        "evaluate_agent.py",
    ):
        shutil.copy2(
            ROOT / name,
            run / "source" / name,
        )

    # ------------------------------------------------------------------
    # RECORD GIT STATE
    # ------------------------------------------------------------------
    try:
        commit = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()

        status = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--short",
            ],
            text=True,
        )

    except (OSError, subprocess.CalledProcessError):
        commit = None
        status = (
            "Git unavailable; source snapshot preserved."
        )

    # ------------------------------------------------------------------
    # RUN METADATA
    # ------------------------------------------------------------------
    metadata = {
        "kind": "development_pilot",
        "env_overrides": env_overrides,
        "splits": effective_splits,
        "ppo": ppo_config,
        "seed": args.seed,
        "requested_steps": args.steps,
        "device": "cpu",
        "versions": versions(),
        "git_commit": commit,
        "git_status": status,
        "normalization": (
            "No VecNormalize; simulator-provided observations."
        ),
        "status": "initializing",
    }

    write_json(
        run / "run.json",
        metadata,
    )

    # ------------------------------------------------------------------
    # CREATE REPRODUCIBLE TRAINING ENVIRONMENT
    # ------------------------------------------------------------------
    env = ReproducibleMetaDriveEnv(
        environment_config(
            "train",
            base=env_overrides,
            splits=effective_splits,
        ),
        training_seed=args.seed,
    )

    model = None
    start = time.perf_counter()

    try:
        # ------------------------------------------------------------------
        # VALIDATE AND RECORD ENVIRONMENT
        # ------------------------------------------------------------------
        validate_spaces(env)

        write_json(
            run / "effective_env_config.json",
            dict(env.config),
        )

        env = Monitor(
            env,
            filename=str(run / "train.monitor.csv"),
        )

        # ------------------------------------------------------------------
        # CREATE PPO MODEL
        # ------------------------------------------------------------------
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            verbose=1,
            seed=args.seed,
            **ppo_config,
        )

        model.set_logger(
            configure(
                str(run / "logs"),
                ["stdout", "csv"],
            )
        )

        # Save initial untrained policy.
        model.save(
            str(checkpoints / "untrained")
        )

        metadata["status"] = "training"

        write_json(
            run / "run.json",
            metadata,
        )

        # ------------------------------------------------------------------
        # TRAINING
        # ------------------------------------------------------------------
        print(
            f"\nTraining {args.run}: "
            f"{args.steps:,} requested steps; CPU; no dropout.",
            flush=True,
        )

        callback = CheckpointCallback(
            save_freq=20_480,
            save_path=str(checkpoints),
            name_prefix="agent_a",
        )

        model.learn(
            total_timesteps=args.steps,
            callback=callback,
            log_interval=5,
        )

        # Save final policy after the final PPO optimization.
        model.save(
            str(checkpoints / "final")
        )

        metadata["status"] = "complete"

    # ------------------------------------------------------------------
    # INTERRUPTED RUN
    # ------------------------------------------------------------------
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"

        if model is not None:
            model.save(
                str(checkpoints / "interrupted")
            )

        print(
            "\nInterrupted checkpoint saved where "
            "model initialization succeeded.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # FAILED RUN
    # ------------------------------------------------------------------
    except Exception as error:
        metadata.update(
            status="failed",
            error=repr(error),
        )

        raise

    # ------------------------------------------------------------------
    # FINALIZE RUN METADATA
    # ------------------------------------------------------------------
    finally:
        metadata["elapsed_seconds"] = (
            time.perf_counter() - start
        )

        metadata["actual_steps"] = (
            int(model.num_timesteps)
            if model is not None
            else 0
        )

        metadata["overall_steps_per_second"] = (
            metadata["actual_steps"]
            / max(
                metadata["elapsed_seconds"],
                1e-9,
            )
        )

        write_json(
            run / "run.json",
            metadata,
        )

        env.close()

    # ------------------------------------------------------------------
    # FINAL STATUS
    # ------------------------------------------------------------------
    print(
        f"\nStatus: {metadata['status']} | "
        f"Actual steps: "
        f"{metadata['actual_steps']:,} | "
        f"Elapsed: "
        f"{metadata['elapsed_seconds']:.1f}s",
        flush=True,
    )

    print(
        f"Run saved: {run}",
        flush=True,
    )

    if metadata["status"] != "complete":
        raise SystemExit(130)


if __name__ == "__main__":
    main()