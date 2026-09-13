"""Clean PPO training. New run folders prevent accidental checkpoint overwrites."""
import argparse
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from metadrive import MetaDriveEnv
from agent_a_config import (ROOT, SPLITS, ENV_CONFIG, PPO_CONFIG, environment_config,
                            run_path, versions, write_json, validate_spaces)


class ReproducibleMetaDriveEnv(MetaDriveEnv):
    def __init__(self, config, training_seed):
        self._training_scenario_rng = np.random.RandomState(training_seed)
        super().__init__(config)

    def reset(self, seed=None):
        if seed is None:
            seed = int(
                self._training_scenario_rng.randint(
                    self.start_index,
                    self.start_index + self.num_scenarios
                )
            )
        return super().reset(seed=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=0, help='PPO training seed, not a map seed.')
    parser.add_argument('--learning-rate', type=float, default=None,
                        help='Optional override for PPO learning rate.')
    parser.add_argument('--n-steps', type=int, default=None,
                        help='Optional override for PPO rollout length.')
    args = parser.parse_args()

    if args.steps <= 0 or args.seed < 0:
        parser.error('steps must be positive; seed must be nonnegative')

    ppo_config = dict(PPO_CONFIG)

    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            parser.error('learning-rate must be positive')
        ppo_config['learning_rate'] = args.learning_rate

    if args.n_steps is not None:
        if args.n_steps <= 1:
            parser.error('n-steps must be greater than 1')
        ppo_config['n_steps'] = args.n_steps

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    run = run_path(args.run)
    run.mkdir(parents=True, exist_ok=False)
    checkpoints = run / 'checkpoints'
    checkpoints.mkdir()
    (run / 'source').mkdir()

    for name in ('agent_a_config.py', 'train_agent_a.py', 'evaluate_agent.py'):
        shutil.copy2(ROOT / name, run / 'source' / name)

    try:
        commit = subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
            text=True
        ).strip()
        status = subprocess.check_output(
            ['git', '-C', str(ROOT), 'status', '--short'],
            text=True
        )
    except (OSError, subprocess.CalledProcessError):
        commit, status = None, 'Git unavailable; source snapshot preserved.'

    metadata = {
        'kind': 'development_pilot',
        'env_overrides': ENV_CONFIG,
        'splits': SPLITS,
        'ppo': ppo_config,
        'seed': args.seed,
        'requested_steps': args.steps,
        'device': 'cpu',
        'versions': versions(),
        'git_commit': commit,
        'git_status': status,
        'normalization': 'No VecNormalize; simulator-provided observations.',
        'status': 'initializing'
    }

    write_json(run / 'run.json', metadata)

    env = ReproducibleMetaDriveEnv(
        environment_config('train'),
        training_seed=args.seed
    )

    model = None
    start = time.perf_counter()

    try:
        validate_spaces(env)
        write_json(run / 'effective_env_config.json', dict(env.config))
        env = Monitor(env, filename=str(run / 'train.monitor.csv'))

        model = PPO(
            'MlpPolicy',
            env,
            device='cpu',
            verbose=1,
            seed=args.seed,
            **ppo_config
        )

        model.set_logger(configure(str(run / 'logs'), ['stdout', 'csv']))
        model.save(str(checkpoints / 'untrained'))

        metadata['status'] = 'training'
        write_json(run / 'run.json', metadata)

        print(
            f'\nTraining {args.run}: {args.steps:,} requested steps; CPU; no dropout.',
            flush=True
        )

        callback = CheckpointCallback(
            save_freq=20_480,
            save_path=str(checkpoints),
            name_prefix='agent_a'
        )

        model.learn(
            total_timesteps=args.steps,
            callback=callback,
            log_interval=5
        )

        model.save(str(checkpoints / 'final'))
        metadata['status'] = 'complete'

    except KeyboardInterrupt:
        metadata['status'] = 'interrupted'
        if model is not None:
            model.save(str(checkpoints / 'interrupted'))
        print('\nInterrupted checkpoint saved where model initialization succeeded.', flush=True)

    except Exception as error:
        metadata.update(status='failed', error=repr(error))
        raise

    finally:
        metadata['elapsed_seconds'] = time.perf_counter() - start
        metadata['actual_steps'] = int(model.num_timesteps) if model is not None else 0
        metadata['overall_steps_per_second'] = (
            metadata['actual_steps'] / max(metadata['elapsed_seconds'], 1e-9)
        )
        write_json(run / 'run.json', metadata)
        env.close()

    print(
        f"\nStatus: {metadata['status']} | "
        f"Actual steps: {metadata['actual_steps']:,} | "
        f"Elapsed: {metadata['elapsed_seconds']:.1f}s",
        flush=True
    )

    print(f'Run saved: {run}', flush=True)

    if metadata['status'] != 'complete':
        raise SystemExit(130)


if __name__ == '__main__':
    main()