"""Validation-only Agent B 20-seed checkpoint learning curve, resumable.

Intentionally calls the EXISTING agent_b/evaluate_agent_b_lane_state.py unchanged.
No training, no model writes, no reserved test scenarios.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'b20_checkpoint_learning_curve'
LOGS = OUT / 'logs'
LOCK = OUT / 'queue.running.lock'
STATE = OUT / 'state.json'
EVENTS = OUT / 'events.jsonl'
SEEDS = range(20)
# All checkpoints are actual multiples of 20,480 PPO rollout steps.
# 20,480 is the earliest saved checkpoint: there is no step-zero checkpoint.
MILESTONES = (20480, 204800, 409600, 614400, 819200, 1024000,
              1228800, 1433600, 1638400, 1843200, 2007040)
CONCURRENCY = 5
EVAL_SEEDS = list(range(1000, 1050))
DROPOUT_BASE = 2000033
_SHA_CACHE = {}
PYTHON = ROOT / '.venv' / 'Scripts' / 'python.exe' if os.name == 'nt' else Path(sys.executable)


def moment():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def load_json(path: Path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)


def write_json_atomic(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp_{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def sha(path: Path):
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    digest = h.hexdigest()
    _SHA_CACHE[key] = digest
    return digest


def run_name(seed):
    return f'b_lane12_burst3_p30_2m_s{seed}'


def run_path(seed):
    return ROOT / 'results' / 'agent_b' / run_name(seed)


def checkpoint_name(steps):
    return f'agent_b_{steps}_steps'


def cp_path(seed, steps):
    return run_path(seed) / 'checkpoints' / (checkpoint_name(steps) + '.zip')


def emit(kind, **kw):
    event = {'time_utc': moment(), 'event': kind, **kw}
    OUT.mkdir(parents=True, exist_ok=True)
    with EVENTS.open('a', encoding='utf-8') as f:
        f.write(json.dumps(event) + '\n')
    write_json_atomic(STATE, event)
    print(f"[{event['time_utc']}] {kind}: {kw}", flush=True)


def is_valid_evaluation(folder: Path, seed: int, steps: int, verify_sha=False):
    """Only reuse completed, compatible original-validator output."""
    try:
        ev_path = folder / 'evaluation.json'
        sum_path = folder / 'summary.json'
        episode_path = folder / 'episodes.csv'
        if not (ev_path.is_file() and sum_path.is_file() and episode_path.is_file()):
            return False
        ev, sm = load_json(ev_path), load_json(sum_path)
        ld = ev['lane_state_dropout']
        smd = sm['lane_state_dropout']
        if ev.get('status') != 'complete' or ev.get('split') != 'validation':
            return False
        if ev.get('run') != run_name(seed):
            return False
        if Path(ev.get('checkpoint', '')).name != checkpoint_name(steps) + '.zip':
            return False
        if ev.get('scenario_seeds') != EVAL_SEEDS or sm.get('episodes') != 50:
            return False
        if (ld.get('masked_indices') != [1, 2] or ld.get('mask_value') != .5 or
            ld.get('target_decision_fraction') != .3 or
            ld.get('burst_length_decisions') != 3 or
            ld.get('dropout_seed_base') != DROPOUT_BASE):
            return False
        if (smd.get('target_decision_fraction') != .3 or
            smd.get('mask_value') != .5):
            return False
        if not (0 <= float(sm['success_rate']) <= 1 and 0 <= float(sm['mean_route_completion']) <= 1.01):
            return False
        with episode_path.open(encoding='utf-8-sig', newline='') as f:
            if sum(1 for _ in csv.DictReader(f)) != 50:
                return False
        if verify_sha and ev.get('checkpoint_sha256') != sha(cp_path(seed, steps)):
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def finished(seed, steps, verify_sha=True):
    directory = run_path(seed) / 'evaluation_lane_state'
    prefix = f'{checkpoint_name(steps)}_lane12_p030_b3_m0p5_'
    if not directory.is_dir():
        return None
    for folder in sorted(directory.iterdir(), key=lambda p: p.name, reverse=True):
        if folder.is_dir() and folder.name.startswith(prefix) and is_valid_evaluation(folder, seed, steps, verify_sha):
            return folder
    return None


def inventory():
    missing = []
    bad_meta = []
    for seed in SEEDS:
        run = run_path(seed)
        meta = run / 'run.json'
        if not meta.is_file():
            bad_meta.append(f'B{seed}: missing run.json')
            continue
        md = load_json(meta)
        if not (md.get('status') == 'complete' and
                md.get('seed') == seed and
                md.get('kind') == 'refined_lane_state_controlled' and
                md.get('actual_steps') == 2007040 and
                md.get('lane_state_dropout', {}).get('type') == 'paired_lane_state_burst' and
                md.get('lane_state_dropout', {}).get('masked_indices') == [1,2] and
                md.get('lane_state_dropout', {}).get('mask_value') == .5 and
                md.get('lane_state_dropout', {}).get('target_decision_fraction') == .30 and
                md.get('lane_state_dropout', {}).get('burst_length_decisions') == 3):
            bad_meta.append(f'B{seed}: unexpected run metadata')
        for step in MILESTONES:
            if not cp_path(seed, step).is_file():
                missing.append(f'B{seed} step {step}')
    if bad_meta or missing:
        raise RuntimeError('Preflight FAILED: ' + '; '.join((bad_meta + missing)[:20]))


def refuse_active_c_queue():
    competing = ROOT / 'results' / 'c20_checkpoint_learning_curve' / 'queue.running.lock'
    if competing.exists():
        raise RuntimeError('Agent C evaluation queue lock exists. Finish C before starting B; do not compete for CPU.')


def preflight(check_import=True):
    if not (ROOT / 'agent_b' / 'evaluate_agent_b_lane_state.py').is_file():
        raise RuntimeError('Missing original evaluator: agent_b/evaluate_agent_b_lane_state.py')
    if not PYTHON.is_file():
        raise RuntimeError(f'Missing Python environment: {PYTHON}')
    inventory()
    if check_import:
        env = os.environ.copy()
        env.update({'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                    'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})
        trial = subprocess.run([str(PYTHON), 'evaluate_agent_b_lane_state.py', '--help'],
                               cwd=str(ROOT / 'agent_b'), capture_output=True, text=True,
                               errors='replace', timeout=120, env=env)
        if trial.returncode != 0 or '--checkpoint' not in trial.stdout or '--episodes' not in trial.stdout:
            raise RuntimeError('Original evaluator import/CLI smoke test failed:\n' +
                               trial.stdout[-1500:] + '\n' + trial.stderr[-3000:])
    already = sum(finished(s, step) is not None for step in MILESTONES for s in SEEDS)
    print(json.dumps({'preflight': 'PASS', 'training': 'NONE', 'agent': 'B',
                      'seeds': '0-19', 'milestones': list(MILESTONES),
                      'eval_scenarios': '1000-1049', 'dropout': '30% fixed 0.5, 3-decision bursts',
                      'saved_evaluations': already, 'total': len(SEEDS)*len(MILESTONES),
                      'new_evaluations_needed': len(SEEDS)*len(MILESTONES)-already,
                      'parallel_evaluations': CONCURRENCY}, indent=2))


def collect():
    """Output numerical results, independent of matplotlib availability."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for step in MILESTONES:
        for seed in SEEDS:
            folder = finished(seed, step)
            if folder is None:
                continue
            summary = load_json(folder / 'summary.json')
            rows.append({'seed': seed, 'training_steps': step,
                         'success_pct': 100 * summary['success_rate'],
                         'route_pct': 100 * summary['mean_route_completion'],
                         'offroad_pct': 100 * summary['off_road_rate'],
                         'collision_pct': 100 * summary['vehicle_collision_rate'],
                         'episodes': summary['episodes'], 'source_summary': str(folder / 'summary.json')})
    detail = OUT / 'B20_Checkpoint_Validation_Results.csv'
    with detail.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['seed','training_steps','success_pct','route_pct',
                                          'offroad_pct','collision_pct','episodes','source_summary'])
        w.writeheader()
        w.writerows(rows)
    aggregates=[]
    for step in MILESTONES:
        values=[r['success_pct'] for r in rows if r['training_steps'] == step]
        routes=[r['route_pct'] for r in rows if r['training_steps'] == step]
        if not values:
            continue
        mean=sum(values)/len(values)
        sd=math.sqrt(sum((v-mean)**2 for v in values)/(len(values)-1)) if len(values)>1 else float('nan')
        aggregates.append({'training_steps':step,'evaluated_seeds':len(values),
                           'mean_success_pct':mean,'sd_success_pp':sd,
                           'mean_route_pct':sum(routes)/len(routes)})
    aggpath=OUT / 'B20_Mean_LearningCurve.csv'
    with aggpath.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['training_steps','evaluated_seeds','mean_success_pct',
                                        'sd_success_pp','mean_route_pct'])
        w.writeheader(); w.writerows(aggregates)
    return rows,aggregates


def render_svg(rows, agg):
    """Dependency-free vector plot; generated even without matplotlib."""
    w,h=1120,650
    left,right,top,bottom=95,55,70,80
    x0,x1=0.0,2.08
    y0,y1=0,max(40,min(100,max(r['success_pct'] for r in rows)+8))
    xx=lambda steps: left+(steps/1e6-x0)/(x1-x0)*(w-left-right)
    yy=lambda val: top+(y1-val)/(y1-y0)*(h-top-bottom)
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 650">',
       '<rect width="1120" height="650" fill="#ffffff"/>',
       '<text x="95" y="35" font-family="Arial,sans-serif" font-size="25" font-weight="bold" fill="#17252c">Agent B — learning curve across 20 training seeds</text>',
       '<text x="95" y="55" font-family="Arial,sans-serif" font-size="13" fill="#42576a">Frozen checkpoint validation · 50 scenarios each · 30% intermittent lane-state dropout</text>']
    for val in range(0,int(y1)+1,10):
        y=yy(val)
        a.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" stroke="#e7edf1"/>')
        a.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="12" fill="#586a77">{val}</text>')
    for val in (0,.5,1,1.5,2):
        x=left+val/x1*(w-left-right)
        a.append(f'<text x="{x:.1f}" y="{h-bottom+23}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#586a77">{val:.1f}M</text>')
    a.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h-bottom}" stroke="#8b9da9"/>')
    a.append(f'<line x1="{left}" y1="{h-bottom}" x2="{w-right}" y2="{h-bottom}" stroke="#8b9da9"/>')
    if len(agg)>=2:
        toppts=' '.join(f"{xx(v['training_steps']):.1f},{yy(min(100,v['mean_success_pct']+v['sd_success_pp'])):.1f}" for v in agg)
        botpts=' '.join(f"{xx(v['training_steps']):.1f},{yy(max(0,v['mean_success_pct']-v['sd_success_pp'])):.1f}" for v in reversed(agg))
        a.append(f'<polygon points="{toppts} {botpts}" fill="#b2d6ed" opacity="0.60"/>')
    for seed in SEEDS:
        vals=sorted((r for r in rows if r['seed']==seed),key=lambda d:d['training_steps'])
        coords=' '.join(f"{xx(v['training_steps']):.1f},{yy(v['success_pct']):.1f}" for v in vals)
        a.append(f'<polyline points="{coords}" fill="none" stroke="#8798a5" opacity="0.40" stroke-width="1.5"/>')
    pts=' '.join(f"{xx(v['training_steps']):.1f},{yy(v['mean_success_pct']):.1f}" for v in agg)
    a.append(f'<polyline points="{pts}" fill="none" stroke="#0b5c8e" stroke-width="4"/>')
    for v in agg:
        a.append(f'<circle cx="{xx(v["training_steps"]):.1f}" cy="{yy(v["mean_success_pct"]):.1f}" r="4" fill="#0b5c8e"/>')
    a.append('<text x="565" y="630" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" fill="#17252c">Training steps</text>')
    a.append('<text transform="translate(28 330) rotate(-90)" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" fill="#17252c">Validation destination success (%)</text>')
    a.append('<line x1="740" y1="97" x2="785" y2="97" stroke="#0b5c8e" stroke-width="4"/>')
    a.append('<text x="793" y="102" font-family="Arial,sans-serif" font-size="13" fill="#17252c">Mean across 20 seeds</text>')
    a.append('<rect x="740" y="113" width="45" height="12" fill="#b2d6ed" opacity="0.7"/>')
    a.append('<text x="793" y="124" font-family="Arial,sans-serif" font-size="13" fill="#17252c">Mean ± 1 seed SD</text>')
    a.append('<line x1="740" y1="140" x2="785" y2="140" stroke="#8798a5" opacity="0.6" stroke-width="1.5"/>')
    a.append('<text x="793" y="145" font-family="Arial,sans-serif" font-size="13" fill="#17252c">Individual seeds</text>')
    a.append('</svg>')
    path=OUT/'B20_LearningCurve_AllSeeds.svg'
    path.write_text('\n'.join(a),encoding='utf-8')
    print('SVG PLOT:',path)
    return path


def plot():
    rows,agg=collect()
    if len(rows) != len(SEEDS)*len(MILESTONES):
        print(f'Incomplete data: {len(rows)}/{len(SEEDS)*len(MILESTONES)} evaluation points; CSVs updated. Not producing a deceptively complete chart.')
        return False
    render_svg(rows,agg)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('SVG + CSVs complete. Optional PNG skipped because matplotlib is not installed.')
        return True
    fig,ax=plt.subplots(figsize=(11.5,6.5))
    for seed in SEEDS:
        d=sorted((r for r in rows if r['seed']==seed),key=lambda p:p['training_steps'])
        ax.plot([v['training_steps']/1e6 for v in d], [v['success_pct'] for v in d],
                color='#8090a0',alpha=.38,lw=1.1)
    x=[a['training_steps']/1e6 for a in agg]
    means=[a['mean_success_pct'] for a in agg]
    sds=[a['sd_success_pp'] for a in agg]
    ax.plot(x,means,lw=3,color='#0b5c8e',marker='o',markersize=5,label='Mean of 20 seeds')
    ax.fill_between(x,[max(0,m-s) for m,s in zip(means,sds)],
                       [min(100,m+s) for m,s in zip(means,sds)],
                       color='#0b5c8e',alpha=.14,label='Mean ± 1 seed SD')
    ax.set(title='Agent B: destination success during training (20 seeds)',
           xlabel='Training steps (millions)',ylabel='Validation destination success (%)')
    ax.set_xlim(0,2.08); ax.set_ylim(bottom=0,top=max(40, min(100,max(r['success_pct'] for r in rows)+6)))
    ax.grid(alpha=.25); ax.legend(loc='best');fig.tight_layout()
    path=OUT/'B20_LearningCurve_AllSeeds.png';fig.savefig(path,dpi=190);plt.close(fig)
    print('PLOT:',path)
    return True


def run():
    # Recheck inside detached process, not just in Start.ps1.
    refuse_active_c_queue()
    preflight(check_import=True)
    OUT.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        raise RuntimeError(f'Queue lock already exists; do not start duplicate workers: {LOCK}')
    with LOCK.open('x',encoding='utf-8') as f:
        f.write(json.dumps({'pid':os.getpid(),'started':moment()})+'\n')
    failed=[]
    try:
        todo=[(s,step) for step in MILESTONES for s in SEEDS if finished(s,step) is None]
        emit('queue-start',needed=len(todo),max_parallel=CONCURRENCY)
        active={}; done=0
        while todo or active:
            while todo and len(active)<CONCURRENCY and not failed:
                seed,step=todo.pop(0)
                if finished(seed,step):
                    done+=1
                    continue
                key=f'B{seed}_{step}'
                LOGS.mkdir(parents=True,exist_ok=True)
                so=(LOGS/(key+'.stdout.log')).open('w',encoding='utf-8')
                se=(LOGS/(key+'.stderr.log')).open('w',encoding='utf-8')
                cmd=[str(PYTHON),'-u','evaluate_agent_b_lane_state.py',
                     '--run',run_name(seed),'--checkpoint',checkpoint_name(step),
                     '--episodes','50','--dropout-fraction','0.30',
                     '--dropout-seed-base',str(DROPOUT_BASE)]
                env=os.environ.copy()
                env.update({'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                            'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'})
                try:
                    process=subprocess.Popen(cmd,cwd=str(ROOT / 'agent_b'),env=env,stdout=so,stderr=se)
                finally:
                    so.close();se.close()
                active[key]=(process,seed,step)
                emit('started',seed=seed,step=step,pid=process.pid,remaining=len(todo))
            if not active:
                break
            for key,(process,seed,step) in list(active.items()):
                code=process.poll()
                if code is None:
                    continue
                active.pop(key)
                if code==0 and finished(seed,step,verify_sha=True) is not None:
                    done+=1
                    emit('verified',seed=seed,step=step,completed_new=done,remaining=len(todo))
                else:
                    failed.append({'seed':seed,'step':step,'exit_code':code,'log':str(LOGS/(key+'.stderr.log'))})
                    emit('FAILED',seed=seed,step=step,exit_code=code,
                         stderr_log=str(LOGS/(key+'.stderr.log')))
            time.sleep(2)
        collect()
        if failed:
            emit('queue-failed',failures=failed)
            raise RuntimeError('Evaluation queue stopped after failure; read failing worker logs. Completed evaluations can be reused safely.')
        full=sum(finished(s,step) is not None for step in MILESTONES for s in SEEDS)
        if full!=len(MILESTONES)*len(SEEDS):
            raise RuntimeError(f'Unexpected incomplete queue despite no reported failures: {full}/220')
        chart=plot()
        emit('ALL-DONE',verified=full,chart_created=chart,
             csv=str(OUT/'B20_Checkpoint_Validation_Results.csv'))
    except Exception:
        emit('controller-exception',traceback=traceback.format_exc()[-5000:])
        raise
    finally:
        LOCK.unlink(missing_ok=True)


def status():
    print('Queue lock:', LOCK.exists())
    if LOCK.exists():
        print('Controller:',LOCK.read_text(encoding='utf-8').strip())
    if STATE.exists():
        print('Last event:',STATE.read_text(encoding='utf-8')[-1500:])
    total=0
    for step in MILESTONES:
        count=sum(finished(s,step) is not None for s in SEEDS)
        total+=count
        print(f'{step:>9,} steps: {count:>2}/20 seeds evaluated')
    print(f'TOTAL {total}/{len(SEEDS)*len(MILESTONES)} complete')
    print('Output:',OUT)
    if EVENTS.exists():
        lines=EVENTS.read_text(encoding='utf-8').splitlines()
        print('Latest events:')
        for line in lines[-6:]:print(line)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['preflight','run','status','plot'])
    args=parser.parse_args()
    if args.action=='preflight':preflight()
    elif args.action=='run':run()
    elif args.action=='status':status()
    elif args.action=='plot':plot()


if __name__=='__main__':
    main()
