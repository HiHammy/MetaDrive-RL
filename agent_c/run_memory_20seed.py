r"""20-seed / four-condition validation-only Agent C LSTM-memory experiment.

Depends on your EXISTING agent_c.evaluate_agent_c; does not reconstruct
MetaDrive configuration, dropout schedule, or evaluator metrics.

From MetaDriveRL project root:
  .\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --dry-run
  .\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --seeds 0,1 --episodes 50
  .\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --seeds 0-19 --episodes 50

To resume an interrupted run, copy the printed session name:
  .\.venv\Scripts\python.exe -m agent_c.run_memory_20seed --session SESSION_NAME --resume --seeds 0-19

Four evaluations per seed: clean/retained, clean/reset, dropout/retained,
dropout/reset. Same 50 validation IDs in all conditions, no new training.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent_c.agent_c_config import PROJECT_ROOT, RESULTS, SPLITS

CONDITIONS = (
    ('clean_retain', 0.00, 'retain'),
    ('clean_reset', 0.00, 'reset'),
    ('dropout30_retain', 0.30, 'retain'),
    ('dropout30_reset', 0.30, 'reset'),
)
EXPECTED_BASELINES = {
    (0, 'clean_retain'): (0.22, 0.5096),
    (0, 'dropout30_retain'): (0.12, 0.3511),
    (1, 'clean_retain'): (0.00, 0.3047),
    (1, 'dropout30_retain'): (0.00, 0.2465),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')


def parse_seeds(value):
    selections = set()
    for part in value.replace(' ', '').split(','):
        if re.fullmatch(r'\d+-\d+', part):
            lo, hi = map(int, part.split('-'))
            if lo > hi:
                raise argparse.ArgumentTypeError('Seed range must be increasing')
            selections.update(range(lo, hi + 1))
        elif re.fullmatch(r'\d+', part):
            selections.add(int(part))
        else:
            raise argparse.ArgumentTypeError(f'Invalid seed expression: {part!r}')
    if not selections or min(selections) < 0 or max(selections) > 19:
        raise argparse.ArgumentTypeError('Only original fixed-mask training seeds 0–19 are allowed')
    return sorted(selections)


def preflight(seeds, episodes):
    if SPLITS['validation'] != [1000, 50] and tuple(SPLITS['validation']) != (1000, 50):
        raise RuntimeError('Original validation split differs from 1000–1049')
    if episodes < 1 or episodes > 50:
        raise RuntimeError('--episodes must be from 1 to 50')
    for required in (PROJECT_ROOT / 'agent_c' / 'evaluate_agent_c.py',
                     PROJECT_ROOT / 'agent_c' / 'eval_memory_reset.py'):
        if not required.is_file():
            raise FileNotFoundError(f'Missing required evaluator/shim: {required}')
    for seed in seeds:
        run = f'c_lane12_lstm64_burst3_p30_2m_s{seed}'
        run_dir = Path(RESULTS) / run
        metadata_file = run_dir / 'run.json'
        weights = run_dir / 'checkpoints' / 'final.zip'
        if not metadata_file.is_file() or not weights.is_file():
            raise FileNotFoundError(f'Missing frozen trained run: {run_dir}')
        meta = read_json(metadata_file)
        if meta.get('status') != 'complete' or meta.get('actual_steps') != 2007040:
            raise RuntimeError(f'Unverified run completion/steps for seed {seed}')
    return True


def execute_evaluation(seed, condition, fraction, memory_mode, episodes, session):
    run = f'c_lane12_lstm64_burst3_p30_2m_s{seed}'
    module = ('agent_c.eval_memory_reset' if memory_mode == 'reset'
              else 'agent_c.evaluate_agent_c')
    cmd = [sys.executable, '-u', '-m', module, '--run', run,
           '--checkpoint', 'final', '--episodes', str(episodes),
           '--dropout-fraction', f'{fraction:.2f}',
           '--dropout-seed-base', '2000033']
    log_path = session / f'{seed:02d}_{condition}.stdout.log'
    # A previous run may have died after creating a log but before completing.
    # Retain that evidence and create a unique retry log on --resume.
    retry = 1
    while log_path.exists():
        log_path = session / f'{seed:02d}_{condition}_attempt{retry}.stdout.log'
        retry += 1
    print(f'\nSTART  seed={seed:02d} condition={condition} episodes={episodes}', flush=True)
    saved_dir = None
    completed_episodes = 0
    with log_path.open('w', encoding='utf-8') as fh:
        fh.write('COMMAND: ' + subprocess.list2cmdline(cmd) + '\n\n')
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                errors='replace', bufsize=1)
        assert proc.stdout is not None
        for raw in proc.stdout:
            fh.write(raw)
            fh.flush()
            line = raw.strip()
            if line.startswith('Seed 10') and 'success=' in line:
                completed_episodes += 1
                if completed_episodes == 1 or completed_episodes % 10 == 0 or completed_episodes == episodes:
                    print(f'   seed {seed:02d} | {condition}: validation episode {completed_episodes}/{episodes}', flush=True)
            for marker in ('Memory-reset validation saved: ', 'Validation saved: '):
                if line.startswith(marker):
                    saved_dir = Path(line[len(marker):].strip())
        return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError(f'Evaluation FAILED, exit {return_code}; see {log_path}')
    if saved_dir is None or not saved_dir.is_dir():
        raise RuntimeError(f'Evaluator completed without a usable output path; see {log_path}')
    summary_path = saved_dir / 'summary.json'
    meta_path = saved_dir / 'evaluation.json'
    if not summary_path.is_file() or not meta_path.is_file():
        raise RuntimeError(f'Missing summary/evaluation JSON under {saved_dir}')
    summary, record = read_json(summary_path), read_json(meta_path)
    if record.get('status') != 'complete' or int(summary['episodes']) != episodes:
        raise RuntimeError('Evaluator did not finish exactly the expected validation scenarios')
    if record.get('scenario_seeds') != list(range(1000, 1000+episodes)):
        raise RuntimeError('Wrong scenario IDs in evaluator record')
    if memory_mode == 'reset':
        intervention = record.get('memory_reset_intervention', {})
        if intervention.get('name') != 'reset_every_decision' or intervention.get('policy_predict_calls', 0) < episodes:
            raise RuntimeError('Memory-reset shim did not verify its intervention')
    else:
        if 'memory_reset_intervention' in record:
            raise RuntimeError('Retained condition unexpectedly uses memory-reset intervention')
    if seed in (0, 1) and episodes == 50 and (seed, condition) in EXPECTED_BASELINES:
        expected_s, expected_route = EXPECTED_BASELINES[(seed, condition)]
        if abs(float(summary['success_rate']) - expected_s) > 0.0001 or abs(float(summary['mean_route_completion']) - expected_route) > 0.002:
            raise RuntimeError('FROZEN BASELINE REPRODUCTION FAILED: seed {}, {}. Expected success {:.1%}, route {:.2%}; got {:.1%}, {:.2%}. Stop and check source/versions.'.format(
                seed, condition, expected_s, expected_route,
                summary['success_rate'], summary['mean_route_completion']))
    result = {
        'seed': seed,
        'condition': condition,
        'fraction': fraction,
        'memory_mode': memory_mode,
        'success_pct': round(float(summary['success_rate']) * 100, 6),
        'route_pct': round(float(summary['mean_route_completion']) * 100, 6),
        'offroad_pct': round(float(summary['off_road_rate']) * 100, 6),
        'vehicle_collision_pct': round(float(summary['vehicle_collision_rate']) * 100, 6),
        'episodes': episodes,
        'source_evaluation': str(saved_dir),
        'model_sha256': record.get('checkpoint_sha256'),
    }
    print('DONE   seed={:02d} {} | success={:.1f}% route={:.1f}% offroad={:.1f}%'.format(
        seed, condition, result['success_pct'], result['route_pct'], result['offroad_pct']), flush=True)
    return result


def ci(values):
    if len(values) < 2:
        return {'mean': values[0] if values else None, 'lower_95': None, 'upper_95': None}
    mean = statistics.mean(values)
    se = statistics.stdev(values) / (len(values) ** 0.5)
    try:
        from scipy.stats import t
        critical = float(t.ppf(0.975, len(values) - 1))
        return {'mean': mean, 'lower_95': mean-critical*se, 'upper_95': mean+critical*se}
    except ImportError:
        return {'mean': mean, 'lower_95': None, 'upper_95': None,
                'warning': 'Install scipy for a 95% t interval; mean is available'}


def write_analysis(session, jobs, seeds):
    complete = []
    for seed in seeds:
        quartet = {mode: jobs.get(f'{seed:02d}_{mode}') for mode, _, _ in CONDITIONS}
        if not all(quartet.values()):
            continue
        row = {'seed': seed}
        for mode, _, _ in CONDITIONS:
            d = quartet[mode]
            row[f'{mode}_success_pct'] = d['success_pct']
            row[f'{mode}_route_pct'] = d['route_pct']
            row[f'{mode}_offroad_pct'] = d['offroad_pct']
        for metric in ('success', 'route', 'offroad'):
            row[f'clean_reset_minus_retain_{metric}_pp'] = row[f'clean_reset_{metric}_pct'] - row[f'clean_retain_{metric}_pct']
            row[f'dropout30_reset_minus_retain_{metric}_pp'] = row[f'dropout30_reset_{metric}_pct'] - row[f'dropout30_retain_{metric}_pct']
            row[f'memory_dropout_interaction_{metric}_pp'] = (
                row[f'dropout30_reset_minus_retain_{metric}_pp'] -
                row[f'clean_reset_minus_retain_{metric}_pp'])
        complete.append(row)
    if not complete:
        return
    csv_file = session / 'per_seed_comparison.csv'
    with csv_file.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=list(complete[0]))
        writer.writeheader(); writer.writerows(complete)
    keys = [k for k in complete[0] if k.endswith('_pp')]
    result = {'number_of_completed_seeds': len(complete),
              'training_seed_replication_unit': True,
              'validation_scenarios_per_condition': complete[0] and jobs[f"{complete[0]['seed']:02d}_clean_retain"]['episodes'],
              'note': 'Reset intervention is out-of-distribution at inference; does NOT establish why PPO trained the LSTM poorly.',
              'seed_level_difference_summary_pp': {k: ci([row[k] for row in complete]) for k in keys}}
    save_json(session / 'seed_level_analysis.json', result)
    print(f'ANALYSIS: {len(complete)} complete training seeds; {csv_file}', flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=parse_seeds, default=parse_seeds('0-19'))
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--session', help='Reuse this named session only together with --resume')
    parser.add_argument('--resume', action='store_true', help='Skip completed jobs in existing session')
    parser.add_argument('--dry-run', action='store_true', help='Verify model and evaluator presence; run no simulation')
    args=parser.parse_args()
    preflight(args.seeds,args.episodes)
    total=len(args.seeds)*len(CONDITIONS)*args.episodes
    print(f'PREFLIGHT PASS: {len(args.seeds)} existing trained seeds; four conditions; {total} validation episodes; test split untouched.', flush=True)
    if args.dry_run:
        for cond,frac,memory in CONDITIONS:print(f'  {cond}: dropout={frac:.0%}, memory={memory}')
        return
    root=Path(RESULTS) / 'diagnostics'
    root.mkdir(exist_ok=True,parents=True)
    name=args.session or ('lstm_memory20_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,120}', name):
        parser.error('Unsafe --session name')
    session=root/name
    if session.exists():
        if not args.resume:
            parser.error('Session already exists; use --resume with --session')
        manifest_file=session/'manifest.json'
        if not manifest_file.exists():
            parser.error('Existing session lacks manifest.json; refusing unsafe resume')
        manifest=read_json(manifest_file)
        if manifest['episodes']!=args.episodes:
            parser.error('Cannot resume with a different number of episodes')
    else:
        if args.resume:
            parser.error('Cannot resume a nonexistent session')
        session.mkdir(exist_ok=False)
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
                  'episodes':args.episodes, 'study':'frozen C final models 0/30 dropout x retain/reset',
                  'test_scenarios_accessed':False,'jobs':{}}
        save_json(session/'manifest.json',manifest)
    print(f'SESSION: {name}',flush=True)
    jobs=manifest['jobs']
    try:
        for seed in args.seeds:
            for cond,frac,mode in CONDITIONS:
                key=f'{seed:02d}_{cond}'
                if key in jobs:
                    print(f'SKIP completed {key}',flush=True)
                    continue
                result=execute_evaluation(seed,cond,frac,mode,args.episodes,session)
                jobs[key]=result
                manifest['last_completed_utc']=datetime.now(timezone.utc).isoformat()
                save_json(session/'manifest.json',manifest)
                write_analysis(session,jobs,args.seeds)
    finally:
        save_json(session/'manifest.json',manifest)
        write_analysis(session,jobs,args.seeds)
    print(f'COMPLETE: saved session {session}',flush=True)


if __name__=='__main__':
    main()
