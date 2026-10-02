"""Evaluate immutable frozen Agent A PPO checkpoints with Agent B's LiDAR dropout.

Run ONLY on validation seeds 1000-1049. Every output goes to a separate results
folder; no files in frozen/, agent_a/, or existing results are modified.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / 'agent_a'))
sys.path.insert(0, str(PROJECT / 'agent_b'))

from agent_a_config import (environment_config, versions, write_json,
                            validate_spaces, episode, summarize)  # noqa: E402
from agent_a_env import AgentAMetaDriveEnv  # noqa: E402
from sensor_dropout import LidarBurstDropout  # noqa: E402

FROZEN = PROJECT / 'frozen' / 'agent_a_v1'
B0_META = PROJECT / 'results' / 'agent_b' / 'b_lidar_burst3_p20_2m_s0' / 'run.json'
EXPECTED_CLEAN = {0: 0.58, 1: 0.58, 2: 0.58, 3: 0.54, 4: 0.68}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_meta(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Missing required file: {path}')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def preflight():
    """Check archives, source identity, baseline configuration, and B0 pilot."""
    manifest = FROZEN / 'model_sha256.txt'
    if not manifest.is_file():
        raise FileNotFoundError(f'Missing frozen hash manifest: {manifest}')
    expected_hashes = {}
    raw_manifest = manifest.read_bytes()
    encoding = "utf-16" if raw_manifest[:2] in (bytes.fromhex("fffe"), bytes.fromhex("feff")) else "utf-8-sig"
    for line in raw_manifest.decode(encoding).splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].startswith('a_whitefix_clean_2m_s'):
            expected_hashes[parts[0]] = parts[1].upper()
    b0 = load_meta(B0_META)
    if (b0.get('status') != 'complete' or b0.get('actual_steps') != 2007040
            or b0['sensor_dropout']['type'] != 'full_frame_lidar_burst'
            or b0['sensor_dropout']['target_decision_fraction'] != 0.20
            or b0['sensor_dropout']['burst_length_decisions'] != 3):
        raise RuntimeError('Existing Agent B seed-0 metadata does not match this study.')
    b_source = PROJECT / 'results' / 'agent_b' / 'b_lidar_burst3_p20_2m_s0' / 'source'
    for name in ('train_agent_b.py', 'agent_b_config.py', 'agent_b_env.py',
                 'sensor_dropout.py', 'smooth_reward.py', 'evaluate_agent_b.py'):
        original, current = b_source / name, PROJECT / 'agent_b' / name
        if not original.is_file() or not current.is_file() or sha256(original) != sha256(current):
            raise RuntimeError(f'Agent B source changed since seed-0 training: {name}. '
                               'Do not mix different implementation versions in this comparison.')
    current_versions = versions()
    for seed in range(5):
        name = f'a_whitefix_clean_2m_s{seed}'
        src = FROZEN / 'runs' / name
        checkpoint = src / 'final.zip'
        metadata = load_meta(src / 'run.json')
        if not checkpoint.is_file() or expected_hashes.get(name) != sha256(checkpoint):
            raise RuntimeError(f'Frozen Agent A checkpoint hash mismatch: {name}')
        if metadata.get('status') != 'complete':
            raise RuntimeError(f'Frozen A run not marked complete: {name}')
        if metadata['splits']['validation'] != [1000, 50]:
            raise RuntimeError(f'Frozen A validation split differs for {name}')
        if b0['splits']['validation'] != [1000, 50]:
            raise RuntimeError('B0 validation split differs from A.')
        # The archived A environment and B0's actual training environment must match.
        # Ignore the deliberate difference in how the policy's observation is masked.
        # Compare decoded JSON values: e.g., 30 and 30.0 represent the same cap.
        if metadata['env_overrides'] != b0['env_overrides']:
            raise RuntimeError(f'A/B environment configuration mismatch for {name}; '
                               'inspect frozen run.json and B0 run.json before comparing.')
        for filename in ('agent_a_config.py', 'agent_a_env.py'):
            archived = src / 'source' / filename
            active = PROJECT / 'agent_a' / filename
            if not archived.is_file() or not active.is_file() or sha256(archived) != sha256(active):
                raise RuntimeError(f'Active Agent A source differs from frozen {name}: {filename}')
        for package, saved_version in metadata['versions']['packages'].items():
            if current_versions['packages'][package].split('+')[0] != saved_version.split('+')[0]:
                raise RuntimeError(f'Package {package} differs from frozen {name}: '
                                   f'{saved_version} vs {current_versions["packages"][package]}')
    print('PASS: five frozen Agent A model hashes, complete metadata, exact A/B '
          'environments, unchanged A/B source, versions, and 50-scenario split.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--seed', type=int, choices=range(5))
    parser.add_argument('--dropout-fraction', type=float, default=0.0)
    parser.add_argument('--dropout-burst', type=int, default=3)
    parser.add_argument('--dropout-seed-base', type=int, default=2000033)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--batch-tag', default='manual')
    args = parser.parse_args()
    if not 0.0 <= args.dropout_fraction <= 1.0 or args.dropout_burst < 1:
        parser.error('Dropout fraction must be in [0,1] and burst >= 1.')
    if args.episodes != 50:
        parser.error('Only the fixed 50 validation scenarios (1000-1049) are allowed in this batch.')
    if not args.batch_tag.replace('_', '').replace('-', '').isalnum():
        parser.error('Batch tag must be alphanumeric with underscores/hyphens.')
    if not args.preflight_only and args.seed is None:
        parser.error('Provide --seed 0 through 4.')

    preflight()
    if args.preflight_only:
        return

    seed = args.seed
    name = f'a_whitefix_clean_2m_s{seed}'
    frozen_run = FROZEN / 'runs' / name
    metadata = load_meta(frozen_run / 'run.json')
    checkpoint = frozen_run / 'final.zip'
    config = environment_config('validation', base=metadata['env_overrides'], splits=metadata['splits'])
    fraction_label = int(round(args.dropout_fraction * 100))
    output = (PROJECT / 'results' / 'agent_a_dropout_eval' / args.batch_tag
              / f'seed{seed}' / f'p{fraction_label:02d}')
    output.mkdir(parents=True, exist_ok=False)
    # A dedicated snapshot and hash record: nothing gets written into frozen/.
    for src in (Path(__file__), PROJECT / 'agent_a' / 'agent_a_config.py',
                PROJECT / 'agent_a' / 'agent_a_env.py',
                PROJECT / 'agent_b' / 'sensor_dropout.py'):
        shutil.copy2(src, output / src.name)
    record = {
        'status': 'started', 'policy': 'frozen_agent_a', 'training_seed': seed,
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'frozen_metadata': str(frozen_run / 'run.json'),
        'scenario_seeds': list(range(1000, 1050)),
        'deterministic_policy': True, 'device': 'cpu',
        'versions': versions(), 'env_config': config,
        'sensor_dropout': {
            'type': 'full_frame_lidar_burst',
            'target_decision_fraction': args.dropout_fraction,
            'burst_length_decisions': args.dropout_burst,
            'mask_value': 0.0, 'masked_python_slice': '35:275',
            'dropout_seed_base': args.dropout_seed_base,
            'per_scenario_rng_seed_rule': 'dropout_seed_base + scenario_seed',
        },
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(output / 'evaluation.json', record)

    from stable_baselines3 import PPO
    base_env = AgentAMetaDriveEnv(config)
    env = LidarBurstDropout(base_env, target_fraction=args.dropout_fraction,
                            burst_length=args.dropout_burst,
                            rng_seed=args.dropout_seed_base)
    rows = []
    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), device='cpu')
        predict = lambda obs: model.predict(obs, deterministic=True)[0]
        with (output / 'episodes.csv').open('w', newline='', encoding='utf-8') as file:
            writer = None
            for scenario in range(1000, 1050):
                rng_seed = args.dropout_seed_base + scenario
                env.rng = np.random.default_rng(rng_seed)
                env.rng_seed = rng_seed
                before = env.statistics()
                row = episode(env, predict, scenario, config['horizon'])
                after = env.statistics()
                decisions = after['actual_policy_decisions'] - before['actual_policy_decisions']
                masked = after['actual_masked_decisions'] - before['actual_masked_decisions']
                row.update({'dropout_rng_seed': rng_seed, 'policy_decisions': decisions,
                            'masked_decisions': masked,
                            'masked_fraction': masked / decisions if decisions else 0.0})
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                rows.append(row)
                print(f'A seed {seed}, scenario {scenario}: success={row["success"]}, '
                      f'collision={row["any_collision"]}, '
                      f'route={row["route_completion"]:.1%}, '
                      f'dropout={row["masked_fraction"]:.1%}', flush=True)
    finally:
        env.close()
    summary = summarize(rows)
    total_masked = sum(r['masked_decisions'] for r in rows)
    total_decisions = sum(r['policy_decisions'] for r in rows)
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
    record['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'evaluation.json', record)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Validation saved: {output}', flush=True)
    if args.dropout_fraction == 0.0 and summary['success_rate'] != EXPECTED_CLEAN[seed]:
        raise RuntimeError(
            f'A seed {seed} clean validation yielded {summary["success_rate"]:.1%} '
            f'instead of archived {EXPECTED_CLEAN[seed]:.1%}. '
            'Stop this seed and investigate baseline reproducibility before comparing dropout.'
        )


if __name__ == '__main__':
    main()
