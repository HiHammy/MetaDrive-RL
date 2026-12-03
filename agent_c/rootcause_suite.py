"""Agent C root-cause diagnostic orchestrator: read-only audit/probes or opt-in fresh pilots.

Requires the existing C:\\Projects\\MetaDriveRL checkout. Does not alter existing runs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results' / 'agent_c'
DIAGS = RESULTS / 'diagnostics'
C_TEMPLATE = 'c_lane12_lstm64_burst3_p30_2m_s{}'
B_TEMPLATE = 'b_lane12_burst3_p30_2m_s{}'
VERSIONS = (('stable-baselines3', '2.5.0'), ('sb3-contrib', '2.5.0'))


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text('no_rows\n', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with Path(path).open('w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def mean(xs):
    v = [x for x in xs if x is not None]
    return statistics.mean(v) if v else None


def read_progress(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def get_column(row, *keys):
    for key in keys:
        if key in row:
            return num(row[key])
    return None


def c_run(seed):
    return RESULTS / C_TEMPLATE.format(seed)


def b_run(seed):
    candidates = [ROOT / 'frozen' / 'agent_b_lane12_v1' / 'runs' / B_TEMPLATE.format(seed),
                  ROOT / 'results' / 'agent_b' / B_TEMPLATE.format(seed)]
    return next((d for d in candidates if (d / 'run.json').is_file()), None)


def check_seed_list(spec):
    found = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a,b = (int(s) for s in part.split('-', 1))
            if a > b:
                raise ValueError('Range must increase')
            found.update(range(a, b+1))
        else:
            found.add(int(part))
    if not found or not found.issubset(set(range(20))):
        raise ValueError('Use a nonempty subset of seed numbers 0-19')
    return sorted(found)


def audit_training_runs(out):
    """Read run.json/source/logs; no model loads, no simulation."""
    inventory, telemetry, controlled_diff, issues = [], [], [], []
    for seed in range(20):
        d = c_run(seed)
        mp = d / 'run.json'
        if not mp.is_file():
            issues.append(f'C seed {seed}: missing {mp}')
            continue
        md = json_read(mp)
        final_path = d / 'checkpoints' / 'final.zip'
        eff = md.get('effective_ppo') or md.get('ppo') or {}
        record = {
            'seed': seed, 'run_dir': str(d), 'status': md.get('status'),
            'actual_steps': md.get('actual_steps'), 'final_exists': final_path.is_file(),
            'learning_rate': eff.get('learning_rate'), 'n_steps': eff.get('n_steps'),
            'batch_size': eff.get('batch_size'), 'n_epochs': eff.get('n_epochs'),
            'target_kl': eff.get('target_kl'),
            'training_seed': md.get('training_seed'),
            'dropout_observed_fraction': (md.get('dropout_observed') or {}).get('actual_masked_fraction'),
            'source_train_exists': (d / 'source' / 'train_agent_c.py').is_file(),
            'source_hash': sha(d / 'source' / 'train_agent_c.py') if (d/'source'/'train_agent_c.py').is_file() else None,
        }
        if md.get('status') != 'complete' or md.get('actual_steps') != 2_007_040 or not final_path.is_file():
            issues.append(f'C seed {seed}: baseline not complete / expected 2,007,040 steps / final.zip missing')
        inventory.append(record)
        bs = b_run(seed)
        if bs is not None:
            bd = json_read(bs/'run.json')
            env_equal = md.get('env_overrides') == bd.get('env_overrides')
            splits_equal = md.get('splits') == bd.get('splits')
            controlled_diff.append({'seed': seed, 'b_run_dir': str(bs),
                                    'env_overrides_equal': env_equal, 'splits_equal': splits_equal,
                                    'b_status': bd.get('status'), 'b_steps': bd.get('actual_steps')})
            if not env_equal or not splits_equal:
                issues.append(f'B/C seed {seed}: environment or scenario splits mismatch')
        for agent, base in [('C', d), ('B', bs)]:
            if base is None:
                continue
            progress = read_progress(base / 'logs' / 'progress.csv')
            if not progress:
                if agent == 'C':
                    issues.append(f'C seed {seed}: no readable logs/progress.csv')
                continue
            kl = [get_column(r, 'train/approx_kl', 'approx_kl') for r in progress]
            clip = [get_column(r, 'train/clip_fraction', 'clip_fraction') for r in progress]
            stds = [get_column(r, 'train/std', 'std') for r in progress]
            rewards = [get_column(r, 'rollout/ep_rew_mean', 'ep_rew_mean') for r in progress]
            lengths = [get_column(r, 'rollout/ep_len_mean', 'ep_len_mean') for r in progress]
            kval = [v for v in kl if v is not None]
            cval = [v for v in clip if v is not None]
            sample = lambda values, n: next((x for x in values[-n:][::-1] if x is not None), None)
            telemetry.append({
                'agent': agent, 'seed': seed, 'run_dir': str(base), 'logged_rows': len(progress),
                'sampled_kl_rows': len(kval), 'max_sampled_kl': max(kval) if kval else None,
                'mean_sampled_kl': mean(kval), 'sampled_kl_gt_002': sum(v > .02 for v in kval),
                'sampled_kl_gt_005': sum(v > .05 for v in kval),
                'sampled_kl_gt_010': sum(v > .10 for v in kval),
                'max_sampled_clip': max(cval) if cval else None,
                'mean_sampled_clip': mean(cval),
                'sampled_clip_gt_020': sum(v > .20 for v in cval),
                'sampled_clip_gt_030': sum(v > .30 for v in cval),
                'last_sampled_std': sample(stds, len(stds)),
                'last_sampled_train_reward': sample(rewards, len(rewards)),
                'last_sampled_episode_len': sample(lengths, len(lengths)),
                'notes': 'Coarse logging: sampled values, not every optimizer minibatch',
            })
    csv_write(out / '01_inventory.csv', inventory)
    csv_write(out / '02_optimizer_telemetry.csv', telemetry)
    csv_write(out / '03_BC_controls.csv', controlled_diff)
    json_write(out / 'audit_issues.json', {'issues': issues, 'c_seeds_found': len(inventory),
                                         'b_controls_found': len(controlled_diff)})
    ctele = [r for r in telemetry if r['agent'] == 'C']
    btele = [r for r in telemetry if r['agent'] == 'B']
    return {'c_runs_found': len(inventory), 'b_runs_found': len(controlled_diff),
            'c_progress_logs': len(ctele), 'b_progress_logs': len(btele),
            'c_seeds_peak_sampled_kl_above_005': sum((r['max_sampled_kl'] or 0) > .05 for r in ctele),
            'b_seeds_peak_sampled_kl_above_005': sum((r['max_sampled_kl'] or 0) > .05 for r in btele),
            'issues': issues, 'source_hashes_c': sorted(set(r['source_hash'] for r in inventory if r['source_hash']))}


def evaluation_dirs_for(d):
    top = d / 'evaluation_lane_state'
    if not top.is_dir():
        return []
    return [p for p in top.iterdir() if p.is_dir() and (p / 'evaluation.json').is_file() and (p/'summary.json').is_file()]


def collect_prior_checkpoints(out):
    """Only already recorded 50-episode validation. Never infer steps from evaluation.training_steps."""
    rows = []
    for seed in range(20):
        for directory in evaluation_dirs_for(c_run(seed)):
            try:
                e = json_read(directory/'evaluation.json')
                s = json_read(directory/'summary.json')
                if e.get('status') != 'complete' or s.get('episodes') != 50:
                    continue
                if e.get('scenario_seeds') != list(range(1000,1050)):
                    continue
                if abs(float(e.get('lane_state_dropout', {}).get('target_decision_fraction', -1)) - .30) > 1e-7:
                    continue
                checkpoint = Path(e['checkpoint']).stem
                if checkpoint != 'final' and not re.fullmatch(r'agent_c_\d+_steps', checkpoint):
                    continue
                weight_path = c_run(seed) / 'checkpoints' / (checkpoint+'.zip')
                if not weight_path.is_file() or e.get('checkpoint_sha256') != sha(weight_path):
                    continue
                step = 2_007_040 if checkpoint == 'final' else int(checkpoint.split('_')[2])
                rows.append({'seed': seed, 'checkpoint': checkpoint, 'step_label': step,
                             'kind': 'post-final-update' if checkpoint=='final' else 'pre-update periodic',
                             'success_pct': 100*float(s['success_rate']),
                             'route_pct': 100*float(s['mean_route_completion']),
                             'offroad_pct': 100*float(s['off_road_rate']),
                             'evidence_dir': str(directory)})
            except (OSError, ValueError, TypeError, KeyError):
                continue
    # Keep most recent *matching* result if repeated runs exist.
    unique = {}
    for r in rows:
        unique[(r['seed'], r['checkpoint'])] = r
    rows = sorted(unique.values(), key=lambda r:(r['seed'],r['step_label'],r['checkpoint']))
    csv_write(out / '04_existing_checkpoint_validation.csv', rows)
    pairs = []
    for seed in range(20):
        found = {r['checkpoint']:r for r in rows if r['seed']==seed}
        pre = found.get('agent_c_2007040_steps')
        post = found.get('final')
        if pre and post:
            pairs.append({'seed': seed,
                          'final_minus_pre_update_success_pp':post['success_pct']-pre['success_pct'],
                          'final_minus_pre_update_route_pp':post['route_pct']-pre['route_pct']})
    csv_write(out / '05_final_update_effect.csv', pairs)
    return {'recorded_50_episode_evaluations_found':len(rows),'pre_vs_post_final_pairs':len(pairs),
            'mean_final_update_success_effect_pp':mean([r['final_minus_pre_update_success_pp'] for r in pairs]),
            'mean_final_update_route_effect_pp':mean([r['final_minus_pre_update_route_pp'] for r in pairs])}


def execute(cmd, logfile, timeout=None):
    logfile = Path(logfile)
    print('EXEC:', subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    with logfile.open('w',encoding='utf-8') as fh:
        fh.write('COMMAND: ' + subprocess.list2cmdline([str(x) for x in cmd])+'\n\n')
        fh.flush()
        p = subprocess.Popen([str(x) for x in cmd], cwd=str(ROOT), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                             text=True, bufsize=1)
        try:
            for raw in p.stdout:
                fh.write(raw)
                fh.flush()
                line=raw.strip()
                if line.startswith(('AGENT C:', 'COLLECTED', 'Status=', 'POLICY PROBE',
                                    'Validation saved:', 'PILOT VARIANT')):
                    print('  '+line, flush=True)
            ret=p.wait(timeout=timeout)
        except KeyboardInterrupt:
            p.terminate()
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired: p.kill()
            raise
    if ret:
        tail='\n'.join(logfile.read_text(encoding='utf-8').splitlines()[-16:])
        raise RuntimeError(f'Command returned {ret}. Log: {logfile}\n{tail}')
    return ret


def execute_probe(out, seeds, episodes):
    if episodes < 1 or episodes > 50:
        raise ValueError('Probe episode count must be between 1 and 50')
    rows = []
    for seed in seeds:
        for frac in (0.0, .30):
            label=f's{seed:02d}_p{int(frac*100):02d}'
            result_path = out / f'probe_{label}.json'
            cmd = [sys.executable,'-u','-m','agent_c.rootcause_probe_actions',
                   '--run',C_TEMPLATE.format(seed), '--episodes',str(episodes),
                   '--dropout-fraction',str(frac),'--out',str(result_path)]
            execute(cmd,out/f'probe_{label}.log')
            record=json_read(result_path)
            rows.append(record)
            csv_write(out/'06_action_probe.csv',rows)
            print('PROBE  seed={} dropout={:.0%} | success={:.1f}% route={:.1f}% steer_sat={:.1f}% throttle_sat={:.1f}%'.format(
                seed,frac,record['success_pct'],record['route_pct'],record['steer_abs_gt095_pct'],record['throttle_abs_gt095_pct']),flush=True)
    return {'probed_conditions':len(rows),'probe_scenarios_each':episodes}


def validate_pilot_preflight(steps,seed):
    if seed not in range(20):
        raise ValueError('Training seed must be 0-19')
    if steps < 204800 or steps % 20480 or steps+20480 > 2_007_040:
        raise ValueError('Pilot steps must be 20480 multiple, at least 204800, and <= 1,986,560')
    src=ROOT/'agent_c'/'train_agent_c.py'
    code=src.read_text(encoding='utf-8')
    needed=('ppo = deepcopy(B_PPO_REFERENCE)', 'model = RecurrentPPO(', 'model.learn(total_timesteps=args.steps',
            'run_dir.mkdir(parents=True, exist_ok=False)', 'md["effective_ppo"]' )
    # The md field is set inside a literal dictionary, not assignment: see check below.
    needed=needed[:-1]+('"effective_ppo": ppo',)
    missing=[fragment for fragment in needed if fragment not in code]
    if missing:
        raise RuntimeError('Installed training source differs from audited trainer; no blind patching: '+str(missing))
    base=c_run(seed)
    if not (base/'run.json').is_file():
        raise FileNotFoundError(f'Frozen C run missing: {base}')
    bm=json_read(base/'run.json')
    if bm.get('status') != 'complete' or bm.get('actual_steps') != 2_007_040:
        raise RuntimeError('Baseline seed model not complete')
    checkpoint=base/'checkpoints'/f'agent_c_{steps+20480}_steps.zip'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Matched post-update comparator missing: {checkpoint}')
    return checkpoint


def run_pilots(out, steps, seed, episodes):
    baseline_checkpoint=validate_pilot_preflight(steps,seed)
    stamp = datetime.now(timezone.utc).strftime('%m%d%H%M%S')
    variations = [('lr1e4', {'learning_rate': .0001}),
                  ('kl002', {'target_kl':.02})]
    manifest={'kind':'separate_fresh_training_optimizer_pilots','original_seed':seed,
              'requested_steps':steps, 'n_steps':20480,'evaluation_episodes':episodes,
              'baseline_checkpoint':str(baseline_checkpoint),'baseline_sha256':sha(baseline_checkpoint),
              'checkpoint_timing':'baseline at steps+20480, saved pre-next-update; weights include update through steps',
              'variants':[]}
    json_write(out/'pilot_manifest.json',manifest)
    for label, overrides in variations:
        name=f'cdiag_{label}_{steps}_s{seed}_{stamp}'
        if (RESULTS/name).exists():
            raise FileExistsError(f'Refusing to overwrite experiment: {RESULTS/name}')
        this={'label':label,'run_name':name,'overrides':overrides,'status':'planned'}
        manifest['variants'].append(this)
        json_write(out/'pilot_manifest.json',manifest)
        cmd=[sys.executable,'-u','-m','agent_c.rootcause_pilot_variant',
             '--run',name,'--seed',str(seed),'--steps',str(steps),'--variant',label,
             '--audit-output',str(out)]
        this['status']='running'
        json_write(out/'pilot_manifest.json',manifest)
        execute(cmd,out/f'train_{label}.log')
        md=json_read(RESULTS/name/'run.json')
        if md.get('status')!='complete' or md.get('actual_steps')!=steps:
            raise RuntimeError(f'Pilot {name} not fully trained: {md.get("status")}, {md.get("actual_steps")}')
        eff=md['effective_ppo']
        for key,val in overrides.items():
            if abs(float(eff[key])-val)>1e-12:
                raise RuntimeError(f'Pilot override {key} was not persisted in actual training metadata')
        this['status']='training_complete'
        json_write(out/'pilot_manifest.json',manifest)
    # All pilots finished, evaluate baseline and pilots on identical scenarios and dropout conditions.
    records=[]
    options=[('baseline',C_TEMPLATE.format(seed),baseline_checkpoint.stem)] + [
        (v['label'],v['run_name'],'final') for v in manifest['variants']]
    for tag, run, checkpoint_name in options:
        for frac in (0.0, .30):
            logfile=out/f'eval_{tag}_p{int(frac*100)}.log'
            execute([sys.executable,'-u','-m','agent_c.evaluate_agent_c',
                     '--run',run,'--checkpoint',checkpoint_name,
                     '--episodes',str(episodes),'--dropout-fraction',str(frac),
                     '--dropout-seed-base','2000033'],logfile)
            # Original evaluator prints actual timestamp output dir, saved in stdout.
            lines=logfile.read_text(encoding='utf-8').splitlines()
            pathlines=[line.split('Validation saved:',1)[1].strip() for line in lines if 'Validation saved:' in line]
            if len(pathlines)!=1:
                raise RuntimeError(f'Cannot verify unique evaluation output directory: {logfile}')
            edir=Path(pathlines[0]); meta=json_read(edir/'evaluation.json'); summ=json_read(edir/'summary.json')
            if meta['status']!='complete' or summ['episodes']!=episodes or meta['scenario_seeds']!=list(range(1000,1000+episodes)):
                raise RuntimeError('Pilot evaluation missing or not on validation scenarios')
            rows={'label':tag,'run':run,'checkpoint':checkpoint_name,'dropout_pct':int(frac*100),
                  'episodes':episodes,'success_pct':100*float(summ['success_rate']),
                  'route_pct':100*float(summ['mean_route_completion']),
                  'offroad_pct':100*float(summ['off_road_rate']),
                  'evidence_dir':str(edir),'model_sha256':meta.get('checkpoint_sha256')}
            records.append(rows);csv_write(out/'pilot_validation_results.csv',records)
            print('VALIDATED',tag, 'dropout',int(frac*100),'success',round(rows['success_pct'],2),
                  'route',round(rows['route_pct'],2),flush=True)
    manifest['status']='completed';json_write(out/'pilot_manifest.json',manifest)
    return {'variants':[v['run_name'] for v in manifest['variants']], 'validated_rows':len(records)}


def main():
    p=argparse.ArgumentParser(description='Read-only multi-test Agent C diagnostic, with opt-in isolated fresh training pilots.')
    p.add_argument('--mode', choices=['diagnose','audit','probe','pilots','pilot-plan'],default='diagnose')
    p.add_argument('--probe-seeds',default='0,4,10,17',help='Original C seeds 0-19 or ranges, default contrasts representative policies')
    p.add_argument('--episodes',type=int,default=10, help='Probe validation scenarios (1..50); pilot evaluations always use --pilot-eval-episodes')
    p.add_argument('--steps',type=int,default=614400,help='Pilot fresh-training environment steps; original n_steps=20480')
    p.add_argument('--seed',type=int,default=0,help='Pilot original seed')
    p.add_argument('--pilot-eval-episodes',type=int,default=50)
    args=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():
        p.error('Run from the MetaDriveRL project root: cd C:\\Projects\\MetaDriveRL')
    if args.mode in ('pilots','pilot-plan'):
        reference=validate_pilot_preflight(args.steps,args.seed)
        print('PILOT PREFLIGHT PASS: baseline',reference, 'variants: lr=0.0001 and target_kl=0.02',flush=True)
        if args.mode=='pilot-plan':
            print('NO TRAINING started. To run: python -m agent_c.rootcause_suite --mode pilots',flush=True)
            return
    DIAGS.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=DIAGS/('rootcause_suite_'+stamp)
    out.mkdir(exist_ok=False)
    print('OUTPUT SESSION:',out,flush=True)
    results={'mode':args.mode,'session':str(out),'started_utc':stamp}
    try:
        if args.mode in ('diagnose','audit'):
            print('\nTEST 1: source/run/config inventory + PPO telemetry across 20 C seeds',flush=True)
            results['audit']=audit_training_runs(out)
            print('AUDIT:',json.dumps({k:v for k,v in results['audit'].items() if k!='issues' and k!='source_hashes_c'}),flush=True)
            print('\nTEST 2: existing 50-episode checkpoint and final optimizer-step comparisons',flush=True)
            results['checkpoints']=collect_prior_checkpoints(out)
            print('CHECKPOINTS:',json.dumps(results['checkpoints']),flush=True)
        if args.mode in ('diagnose','probe'):
            print('\nTEST 3: read-only action and LSTM state probe; validates existing checkpoints',flush=True)
            results['action_probe']=execute_probe(out,check_seed_list(args.probe_seeds),args.episodes)
        if args.mode=='pilots':
            print('\nCAUSAL PILOTS: independently fresh training, TWO single-variable overrides',flush=True)
            results['pilots']=run_pilots(out,args.steps,args.seed,args.pilot_eval_episodes)
        results['status']='complete'
    except BaseException as e:
        results['status']='interrupted_or_failed';results['error']=repr(e)
        json_write(out/'session_summary.json',results)
        raise
    finally:
        json_write(out/'session_summary.json',results)
    print('\nCOMPLETE. All saved under',out,flush=True)
    print('Send me session_summary.json and the CSV files from this directory for analysis.',flush=True)

if __name__=='__main__':
    main()
