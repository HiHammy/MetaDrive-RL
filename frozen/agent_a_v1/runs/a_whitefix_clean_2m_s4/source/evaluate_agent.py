"""Frozen-checkpoint validation. Final test scenarios are intentionally inaccessible here."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import shutil
from agent_a_config import (ROOT, environment_config, run_path, versions, write_json,
                            validate_spaces, episode, summarize)
from copy import deepcopy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--checkpoint', default='final', help='Checkpoint basename, without .zip')
    parser.add_argument('--episodes', type=int, default=10)
    args = parser.parse_args()
    if not args.checkpoint or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.checkpoint):
        parser.error('Use a checkpoint basename, not a path.')
    run = run_path(args.run)
    metadata = json.loads((run / 'run.json').read_text(encoding='utf-8'))
    start_seed, count = metadata['splits']['validation']
    if not 1 <= args.episodes <= count:
        parser.error(f'episodes must be between 1 and {count}')
    checkpoint = run / 'checkpoints' / (args.checkpoint + '.zip')
    if not checkpoint.is_file():
        parser.error(f'Checkpoint not found: {checkpoint}')
    current = versions()
    for package, saved in metadata['versions']['packages'].items():
        # CPU/CUDA wheel suffixes may differ across operating systems.
        if current['packages'][package].split('+')[0] != saved.split('+')[0]:
            raise RuntimeError(f'{package} version mismatch: saved {saved}, current {current["packages"][package]}')
    #from metadrive import MetaDriveEnv
    from agent_a_env import AgentAMetaDriveEnv
    from stable_baselines3 import PPO
    config = environment_config('validation', metadata['env_overrides'], metadata['splits'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = run / 'evaluation' / f'{args.checkpoint}_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    #shutil.copy2(ROOT / 'evaluate_agent.py', output / 'evaluate_agent.py')
    #shutil.copy2(ROOT / 'agent_a_config.py', output / 'agent_a_config.py')
    shutil.copy2(ROOT / 'evaluate_agent.py', output / 'evaluate_agent.py')
    shutil.copy2(ROOT / 'agent_a_config.py', output / 'agent_a_config.py')
    shutil.copy2(ROOT / 'agent_a_env.py', output / 'agent_a_env.py')
    write_json(output / 'evaluation.json', {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'scenario_seeds': list(range(start_seed, start_seed + args.episodes)),
        'deterministic': True, 'device': 'cpu', 'versions': current,
        'env_config': config, 'split': 'validation', 'status': 'started'})
    #env = MetaDriveEnv(config)
    env = AgentAMetaDriveEnv(config)
    rows = []
    try:
        validate_spaces(env)
        model = PPO.load(str(checkpoint), env=env, device='cpu')
        predict = lambda obs: model.predict(obs, deterministic=True)[0]
        with (output / 'episodes.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = None
            for seed in range(start_seed, start_seed + args.episodes):
                row = episode(env, predict, seed, config['horizon'])
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                print(f"Seed {seed}: success={row['success']} collision={row['any_collision']} "
                      f"offroad={row['out_of_road']} route={row['route_completion']:.1%} "
                      f"reward={row['episode_reward']:.2f}", flush=True)
    finally:
        env.close()
    summary = summarize(rows)
    write_json(output / 'summary.json', summary)
    record = json.loads((output / 'evaluation.json').read_text(encoding='utf-8'))
    record['status'] = 'complete'
    write_json(output / 'evaluation.json', record)
    print('\n' + json.dumps(summary, indent=2), flush=True)
    print(f'Validation saved: {output}', flush=True)


if __name__ == '__main__':
    main()
