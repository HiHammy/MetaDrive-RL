"""Read-only before/after action audit for a randomized-mask RecurrentPPO run.

Loads two saved RecurrentPPO periodic checkpoints and replays identical validation
scenario seeds (1000..1049) under the frozen random-per-outage evaluator protocol.
Never trains, resumes, rewrites or renames saved model files. Outputs new timestamped
CSV + JSON in results/agent_random/<run>/diagnostics/.

Initial model actions can be directly compared ONLY if first policy observations
match, which is explicitly tested and recorded. Subsequent actions are summaries
of DIFFERENT closed-loop trajectories, not same-state counterfactual comparisons.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sb3_contrib import RecurrentPPO
from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_c.agent_c_config import SPLITS, PROJECT_ROOT, environment_config
from agent_random.random_dropout import UniformOutageDropout

DROPOUT_SEED = 2_000_033
REPLACEMENT_SEED = 6_700_033
FLAG_FIELDS = ('out_of_road', 'crash_vehicle', 'crash_object', 'crash_building',
               'crash_human', 'crash_sidewalk')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_one(model, checkpoint_name, episodes, decision_records):
    base_env = AgentBMetaDriveEnv(environment_config('validation'))
    env = UniformOutageDropout(base_env, target_fraction=0.30, burst_length=3,
                               rng_seed=DROPOUT_SEED,
                               replacement_rng_seed=REPLACEMENT_SEED)
    results = []
    first_observations = {}
    try:
        for scenario in range(1000, 1000 + episodes):
            env.rng_seed = DROPOUT_SEED + scenario
            env.rng = np.random.default_rng(env.rng_seed)
            env.replacement_rng_seed = REPLACEMENT_SEED + scenario
            env.replacement_rng = np.random.default_rng(env.replacement_rng_seed)
            env.current_pair = None
            env.last_drawn_burst_id = -1
            obs, _ = env.reset(seed=scenario)
            first_observations[scenario] = np.array(obs, copy=True)
            state = None
            episode_start = np.array([True], dtype=bool)
            st, ac = [], []
            flags = {f: False for f in FLAG_FIELDS}
            masked_steps = 0
            masked = False
            # Based on verified random-mask evaluator: detect masked observations
            # via the wrapper's own policy-decision counter, not float equality.
            masked_before = env.masked_decisions
            for t in range(1, int(base_env.config['horizon']) + 1):
                obs_before = np.array(obs, copy=True)
                action, state = model.predict(obs, state=state,
                                              episode_start=episode_start,
                                              deterministic=True)
                episode_start[0] = False
                steering, longitudinal = (float(x) for x in np.asarray(action).reshape(-1)[:2])
                st.append(steering)
                ac.append(longitudinal)
                prev_masked = env.masked_decisions
                obs, reward, terminated, truncated, info = env.step(action)
                # The masked indicator for the first decision is not reliably
                # recoverable from sentinel equality under random replacement;
                # use the evaluator's decision-counter difference as in its loop.
                mask_on_next = int(env.masked_decisions != prev_masked)
                masked_steps += int(masked)
                masked = bool(mask_on_next)
                if t <= 30:
                    decision_records.append({
                        'checkpoint': checkpoint_name, 'scenario': scenario,
                        'decision': t, 'steering': steering,
                        'longitudinal': longitudinal,
                        'obs_index1': float(obs_before[1]),
                        'obs_index2': float(obs_before[2]),
                        'next_reward': float(reward),
                        'next_route_completion': float(info.get('route_completion', float('nan'))),
                        'terminated': bool(terminated), 'truncated': bool(truncated),
                        'next_out_of_road': bool(info.get('out_of_road', False)),
                    })
                for f in FLAG_FIELDS:
                    flags[f] |= bool(info.get(f, False))
                if terminated or truncated:
                    break
            else:
                raise RuntimeError(f'Expected terminal/truncation for scenario {scenario}')
            results.append({
                'checkpoint': checkpoint_name, 'scenario': scenario,
                'success': int(bool(info.get('arrive_dest', False))),
                'route_completion': float(info['route_completion']),
                'offroad': int(flags['out_of_road']),
                'any_collision': int(any(flags[f] for f in FLAG_FIELDS if f.startswith('crash_'))),
                'steps': len(st),
                'first_steering': st[0], 'first_longitudinal': ac[0],
                'mean_steering': float(np.mean(st)),
                'sd_steering': float(np.std(st)),
                'min_steering': min(st), 'max_steering': max(st),
                'mean_abs_steering': float(np.mean(np.abs(st))),
                'positive_steering_fraction': float(np.mean(np.array(st) > 0)),
                'mean_longitudinal': float(np.mean(ac)),
                'full_throttle_fraction': float(np.mean(np.array(ac) >= 0.99)),
            })
            print(f' {checkpoint_name} seed={scenario} steps={len(st)} '
                  f'route={results[-1]["route_completion"]:.1%} '
                  f'success={bool(results[-1]["success"])} '
                  f'steer_mean={results[-1]["mean_steering"]:+.3f} '
                  f'steer_sd={results[-1]["sd_steering"]:.3f} '
                  f'throttle_mean={results[-1]["mean_longitudinal"]:+.3f}', flush=True)
    finally:
        env.close()
    return results, first_observations


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    def avg(k): return float(np.mean([float(r[k]) for r in rows]))
    return {
        'episodes': len(rows),
        'success_rate': avg('success'),
        'route_completion_mean': avg('route_completion'),
        'offroad_rate': avg('offroad'),
        'any_collision_rate': avg('any_collision'),
        'mean_steps': avg('steps'),
        'mean_steering_episode_weighted': avg('mean_steering'),
        'mean_abs_steering_episode_weighted': avg('mean_abs_steering'),
        'mean_steering_sd_episode_weighted': avg('sd_steering'),
        'mean_longitudinal_episode_weighted': avg('mean_longitudinal'),
        'mean_full_throttle_fraction_episode_weighted': avg('full_throttle_fraction'),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', default='c_rand_outage_p30_2m_s0')
    p.add_argument('--before', default='agent_c_1945600_steps')
    p.add_argument('--after', default='agent_c_1966080_steps')
    p.add_argument('--episodes', type=int, default=10)
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}', args.run):
        p.error('Invalid run name')
    if not 1 <= args.episodes <= 50:
        p.error('--episodes must be 1..50')
    if SPLITS['validation'] != [1000, 50] or SPLITS['test_reserved'] != [2000, 100]:
        raise RuntimeError('Dataset splits changed; stop before reserved-test use')
    if args.before == args.after:
        p.error('before and after must be different')
    base = PROJECT_ROOT / 'results' / 'agent_random' / args.run
    metadata = json.loads((base / 'run.json').read_text(encoding='utf-8'))
    if metadata.get('agent') != 'C' or metadata.get('status') != 'complete':
        raise RuntimeError('Expected a completed Agent C run')
    records, checkpoint_info, observation_sets, summaries = [], [], {}, {}
    for name in (args.before, args.after):
        match = re.fullmatch(r'agent_c_(\d+)_steps', name)
        if not match or int(match.group(1)) > metadata['actual_steps']:
            p.error(f'Unexpected checkpoint name: {name}')
        path = base / 'checkpoints' / f'{name}.zip'
        if not path.is_file():
            raise FileNotFoundError(path)
        model = RecurrentPPO.load(str(path), device='cpu')
        if model.num_timesteps != int(match.group(1)):
            raise RuntimeError(f'Checkpoint step mismatch: {name}')
        if model.observation_space.shape != (275,) or model.action_space.shape != (2,):
            raise RuntimeError(f'Unexpected policy spaces: {name}')
        print(f'== {name} ==', flush=True)
        rows, first_obs = run_one(model, name, args.episodes, records)
        observation_sets[name] = first_obs
        summaries[name] = summarize(rows)
        checkpoint_info.append({'name': name, 'model_num_timesteps': model.num_timesteps,
                                'sha256': sha256(path), 'path': str(path)})
        if name == args.before:
            before_rows = rows
        else:
            after_rows = rows
    matching = []
    for scenario in range(1000, 1000 + args.episodes):
        left = observation_sets[args.before][scenario]
        right = observation_sets[args.after][scenario]
        matching.append({'scenario': scenario,
                         'initial_observation_exact_match': bool(np.array_equal(left, right)),
                         'initial_observation_max_abs_difference': float(np.max(np.abs(left - right))),
                         'first_steering_difference_after_minus_before': float(
                             after_rows[scenario - 1000]['first_steering'] -
                             before_rows[scenario - 1000]['first_steering']),
                         'first_longitudinal_difference_after_minus_before': float(
                             after_rows[scenario - 1000]['first_longitudinal'] -
                             before_rows[scenario - 1000]['first_longitudinal'])})
    out = base / 'diagnostics' / ('collapse_actions_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'episodes.csv', before_rows + after_rows)
    write_csv(out / 'first_actions.csv', matching)
    write_csv(out / 'first30_decisions.csv', records)
    manifest = {
        'run': args.run, 'training_protocol': 'random U[0,1) held per 3-decision dropout burst',
        'evaluation': {'start': 1000, 'count': args.episodes, 'dropout': 0.30},
        'checkpoints': checkpoint_info, 'summaries': summaries,
        'initial_observations_match_all': all(r['initial_observation_exact_match'] for r in matching),
        'initial_first_action_difference_note': 'Only meaningful as same-state comparison when initial_observation_exact_match is true.',
        'subsequent_action_difference_note': 'Rollouts are distinct closed-loop trajectories; not counterfactual same-state effects.',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for name in (args.before, args.after):
        print('SUMMARY ' + name + ': ' + json.dumps(summaries[name]), flush=True)
    print('INITIAL OBSERVATIONS MATCH ALL:', manifest['initial_observations_match_all'])
    print('RESULTS:', out)

if __name__ == '__main__':
    main()
