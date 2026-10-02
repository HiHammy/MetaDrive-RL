"""Evaluate a saved Agent B PPO policy on reserved validation scenarios.

Applies the same LiDAR-only full-frame burst mask as training, with a distinct,
per-scenario evaluation RNG seed so models see reproducible corruption schedules
for as long as they follow the same decision timeline. Final test seeds are
intentionally unavailable through this script.
"""
import argparse
import csv
from datetime import datetime, timezone
from copy import deepcopy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from agent_b_config import ROOT, environment_config, run_path, versions, write_json, validate_spaces, episode, summarize
from sensor_dropout import LidarBurstDropout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, help='Existing Agent B run name under results/agent_b')
    parser.add_argument('--checkpoint', default='final', help='Checkpoint basename, without .zip')
    parser.add_argument('--episodes', type=int, default=2, help='First N validation scenarios (max 50)')
    parser.add_argument('--dropout-fraction', type=float, default=0.0,
                        help='Target fraction of decisions with no LiDAR rays (0 to 1)')
    parser.add_argument('--dropout-burst', type=int, default=3,
                        help='Outage length in consecutive policy decisions')
    parser.add_argument('--dropout-seed-base', type=int, default=2000033,
                        help='Separate evaluation mask seed base, plus each scenario seed')
    args = parser.parse_args()
    if not args.checkpoint or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.checkpoint):
        parser.error('Use a checkpoint basename, not a path.')
    if not 0.0 <= args.dropout_fraction <= 1.0:
        parser.error('--dropout-fraction must be between 0 and 1')
    if args.dropout_burst < 1:
        parser.error('--dropout-burst must be at least 1')
    if args.dropout_seed_base < 0:
        parser.error('--dropout-seed-base must be nonnegative')

    run = run_path(args.run)
    metadata_file = run / 'run.json'
    if not metadata_file.is_file():
        parser.error(f'Agent B training metadata not found: {metadata_file}')
    metadata = json.loads(metadata_file.read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete':
        parser.error(f'Refusing to evaluate incomplete training run: {metadata.get("status")}')
    start_seed, count = metadata['splits']['validation']
    if not 1 <= args.episodes <= count:
        parser.error(f'--episodes must be between 1 and {count}')
    checkpoint = run / 'checkpoints' / f'{args.checkpoint}.zip'
    if not checkpoint.is_file():
        parser.error(f'Checkpoint not found: {checkpoint}')

    current = versions()
    for package, saved in metadata['versions']['packages'].items():
        if current['packages'][package].split('+')[0] != saved.split('+')[0]:
            raise RuntimeError(f'{package} version mismatch: saved {saved}, current {current["packages"][package]}')

    from agent_b_env import AgentBMetaDriveEnv
    from stable_baselines3 import PPO
    config = environment_config('validation', base=metadata['env_overrides'], splits=metadata['splits'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    label = f'{args.checkpoint}_lidar_p{round(args.dropout_fraction*100):02d}_b{args.dropout_burst}_{stamp}'
    output = run / 'evaluation' / label
    output.mkdir(parents=True, exist_ok=False)
    # Snapshot the executing evaluator, including exact corruption implementation.
    shutil.copy2(Path(__file__).resolve(), output / 'evaluate_agent_b.py')
    for name in ('agent_b_config.py', 'agent_b_env.py', 'sensor_dropout.py'):
        shutil.copy2(ROOT / name, output / name)
    record = {
        'run': args.run,
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'split': 'validation',
        'scenario_seeds': list(range(start_seed, start_seed + args.episodes)),
        'deterministic_policy': True, 'device': 'cpu', 'versions': current,
        'env_config': config,
        'sensor_dropout': {
            'type': 'full_frame_lidar_burst',
            'target_decision_fraction': args.dropout_fraction,
            'burst_length_decisions': args.dropout_burst,
            'mask_value': 0.0,
            'masked_python_slice': '35:275',
            'per_scenario_rng_seed_rule': 'dropout_seed_base + scenario_seed',
            'dropout_seed_base': args.dropout_seed_base,
        },
        'status': 'started',
    }
    write_json(output / 'evaluation.json', record)
    base_env = AgentBMetaDriveEnv(config)
    env = LidarBurstDropout(base_env, target_fraction=args.dropout_fraction,
                            burst_length=args.dropout_burst,
                            rng_seed=args.dropout_seed_base)
    rows = []
    try:
        validate_spaces(env)
        # Policy only: evaluation environment is driven explicitly below.
        model = PPO.load(str(checkpoint), device='cpu')
        predict = lambda obs: model.predict(obs, deterministic=True)[0]
        with (output / 'episodes.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = None
            for seed in range(start_seed, start_seed + args.episodes):
                # Independent per-scenario stream, unchanged by earlier episode lengths.
                this_rng_seed = args.dropout_seed_base + seed
                env.rng = np.random.default_rng(this_rng_seed)
                env.rng_seed = this_rng_seed
                before = env.statistics()
                row = episode(env, predict, seed, config['horizon'])
                after = env.statistics()
                policy_decisions = after['actual_policy_decisions'] - before['actual_policy_decisions']
                masked_decisions = after['actual_masked_decisions'] - before['actual_masked_decisions']
                row.update({
                    'dropout_rng_seed': this_rng_seed,
                    'policy_decisions': policy_decisions,
                    'masked_decisions': masked_decisions,
                    'masked_fraction': masked_decisions / policy_decisions if policy_decisions else 0.0,
                })
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"Seed {seed}: success={row['success']} collision={row['any_collision']} "
                      f"offroad={row['out_of_road']} route={row['route_completion']:.1%} "
                      f"reward={row['episode_reward']:.2f} "
                      f"dropout={row['masked_fraction']:.1%} ({masked_decisions}/{policy_decisions})", flush=True)
    finally:
        env.close()

    summary = summarize(rows)
    total_masked = sum(row['masked_decisions'] for row in rows)
    total_decisions = sum(row['policy_decisions'] for row in rows)
    summary['sensor_dropout'] = {
        'target_decision_fraction': args.dropout_fraction,
        'actual_masked_decisions': total_masked,
        'actual_policy_decisions': total_decisions,
        'actual_masked_fraction': total_masked / total_decisions if total_decisions else 0.0,
        'burst_length_decisions': args.dropout_burst,
        'dropout_seed_base': args.dropout_seed_base,
    }
    write_json(output / 'summary.json', summary)
    record['status'] = 'complete'
    record['sensor_dropout'].update(summary['sensor_dropout'])
    write_json(output / 'evaluation.json', record)
    print('\n' + json.dumps(summary, indent=2), flush=True)
    print(f'Validation saved: {output}', flush=True)


if __name__ == '__main__':
    main()
