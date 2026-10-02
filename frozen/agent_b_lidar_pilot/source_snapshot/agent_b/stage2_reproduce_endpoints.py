"""Stage 2: reproduce Agent B endpoint results using the existing evaluator.

Runs B10 and B20 training seeds 0..4 at 0% and 100% evaluation dropout,
over all 50 validation scenarios. No training or final-test scenarios are used.
"""
import argparse, csv, hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

RUNS={
 'B10':[f'b_lidar_burst3_p10_2m_s{i}' for i in range(5)],
 'B20':[f'b_lidar_burst3_p20_2m_s{i}' for i in range(5)],
}
EVAL_LEVELS=(0.0,1.0)
EPISODES=50
DROP_BURST=3
DROP_SEED_BASE=2000033
METRICS=('DestinationSuccess','VehicleCollision','AnyCollision','OffRoad','RouteCompletion','MeanReward','MeanEpisodeLength')

def sha256_file(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write_json(p,o): Path(p).write_text(json.dumps(o,indent=2),encoding='utf-8')
def write_csv(p,rows,fieldnames=None):
    if not rows: return
    if fieldnames is None: fieldnames=list(rows[0].keys())
    with Path(p).open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fieldnames); w.writeheader(); w.writerows(rows)

def load_reference(path):
    out={}
    with Path(path).open(newline='',encoding='utf-8') as h:
        for r in csv.DictReader(h):
            out[(r['Condition'],int(r['TrainingSeed']),int(float(r['EvalDropoutPercent'])))]=r
    return out

def preflight(root):
    errors=[]; rows=[]
    ev=root/'agent_b'/'evaluate_agent_b.py'
    if not ev.is_file(): errors.append(f'Missing evaluator: {ev}')
    for cond,names in RUNS.items():
        for seed,name in enumerate(names):
            rd=root/'results'/'agent_b'/name
            meta=rd/'run.json'; ck=rd/'checkpoints'/'final.zip'
            if not meta.is_file(): errors.append(f'Missing run.json: {meta}'); continue
            m=read_json(meta)
            if m.get('status')!='complete': errors.append(f'{name}: status={m.get("status")}')
            if m.get('splits',{}).get('validation') != [1000,50]: errors.append(f'{name}: validation split mismatch')
            test=m.get('splits',{}).get('test_reserved')
            if test is not None and test != [2000,100]: errors.append(f'{name}: unexpected test_reserved {test}')
            if not ck.is_file(): errors.append(f'Missing checkpoint: {ck}'); h=None
            else: h=sha256_file(ck)
            rows.append({'condition':cond,'seed':seed,'run':name,'checkpoint_sha256':h,'validation':m.get('splits',{}).get('validation'),'test_reserved':test})
    if errors: raise RuntimeError('STAGE-2 PREFLIGHT FAILED:\n  - '+'\n  - '.join(errors))
    return rows

def run_one(root,python_exe,outdir,cond,seed,run_name,dropout):
    pct=int(round(dropout*100)); label=f'{cond}_s{seed}_p{pct:03d}'; log=outdir/f'{label}.log'
    cmd=[str(python_exe),str(root/'agent_b'/'evaluate_agent_b.py'),'--run',run_name,'--episodes',str(EPISODES),'--dropout-fraction',str(dropout),'--dropout-burst',str(DROP_BURST),'--dropout-seed-base',str(DROP_SEED_BASE)]
    with log.open('w',encoding='utf-8') as h:
        proc=subprocess.run(cmd,cwd=root,stdout=h,stderr=subprocess.STDOUT,text=True)
    txt=log.read_text(encoding='utf-8',errors='replace')
    if proc.returncode!=0: raise RuntimeError(f'{label} failed; see {log}')
    saved=None
    for line in reversed(txt.splitlines()):
        if line.startswith('Validation saved: '): saved=Path(line.split('Validation saved: ',1)[1].strip()); break
    if saved is None: raise RuntimeError(f'{label}: output directory not found in log')
    sp=saved/'summary.json'; ep=saved/'evaluation.json'
    if not sp.is_file() or not ep.is_file(): raise RuntimeError(f'{label}: missing summary/evaluation json')
    s=read_json(sp); e=read_json(ep)
    if s.get('episodes')!=EPISODES: raise RuntimeError(f'{label}: episodes={s.get("episodes")}')
    if e.get('scenario_seeds') != list(range(1000,1050)): raise RuntimeError(f'{label}: scenario seeds not 1000..1049')
    d=s.get('sensor_dropout',{}); actual=float(d.get('actual_masked_fraction',-1))
    if dropout==0.0 and actual!=0.0: raise RuntimeError(f'{label}: 0% produced {actual}')
    if dropout==1.0 and actual!=1.0: raise RuntimeError(f'{label}: 100% produced {actual}')
    return {
      'Condition':cond,'TrainingDropoutPercent':10 if cond=='B10' else 20,'ModelRun':run_name,'TrainingSeed':seed,
      'EvalDropoutPercent':pct,'Status':'complete','DestinationSuccess':float(s['success_rate']),'VehicleCollision':float(s['vehicle_collision_rate']),
      'AnyCollision':float(s['any_collision_rate']),'OffRoad':float(s['off_road_rate']),'RouteCompletion':float(s['mean_route_completion']),
      'MeanReward':float(s['mean_episode_reward']),'MeanEpisodeLength':float(s['mean_episode_length']),'ActualEvalDropout':actual,'Episodes':int(s['episodes']),
      'CheckpointSHA256':e.get('checkpoint_sha256'),'SummaryPath':str(sp),'EvaluationPath':str(ep),'LogPath':str(log)
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--reference',required=True); args=ap.parse_args()
    if not 1<=args.workers<=8: ap.error('--workers must be 1..8')
    root=Path.cwd(); py=root/'.venv'/'Scripts'/'python.exe'
    if not py.is_file(): raise RuntimeError(f'Venv Python missing: {py}')
    ref_path=Path(args.reference)
    if not ref_path.is_file(): raise RuntimeError(f'Reference missing: {ref_path}')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'); out=root/'parallel_logs'/f'stage2_endpoint_reproduction_{stamp}'; out.mkdir(parents=True,exist_ok=False)
    write_json(out/'preflight.json',preflight(root))
    jobs=[(c,s,n,d) for c,names in RUNS.items() for s,n in enumerate(names) for d in EVAL_LEVELS]
    print('STAGE 2 PREFLIGHT PASS'); print(f'Total evaluations: {len(jobs)} | total episodes: {len(jobs)*EPISODES} | workers: {args.workers}'); print(f'Output: {out}\n')
    fresh=[]; failures=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fmap={pool.submit(run_one,root,py,out,c,s,n,d):(c,s,d) for c,s,n,d in jobs}
        for f in as_completed(fmap):
            c,s,d=fmap[f]; pct=int(d*100)
            try:
                r=f.result(); fresh.append(r); print(f'PASS {c} seed {s} eval {pct:3d}% | success={r["DestinationSuccess"]:.1%} | actual_drop={r["ActualEvalDropout"]:.1%}',flush=True)
            except Exception as exc:
                failures.append({'Condition':c,'TrainingSeed':s,'EvalDropoutPercent':pct,'Error':str(exc)}); print(f'FAIL {c} seed {s} eval {pct:3d}% | {exc}',flush=True)
    if failures:
        write_csv(out/'failures.csv',failures); raise RuntimeError(f'{len(failures)} evaluations failed; see failures.csv')
    fresh.sort(key=lambda r:(r['Condition'],r['TrainingSeed'],r['EvalDropoutPercent'])); write_csv(out/'stage2_fresh_endpoints.csv',fresh)
    ref=load_reference(ref_path); comps=[]
    for r in fresh:
        key=(r['Condition'],r['TrainingSeed'],r['EvalDropoutPercent']); old=ref[key]; c={'Condition':r['Condition'],'TrainingSeed':r['TrainingSeed'],'EvalDropoutPercent':r['EvalDropoutPercent']}
        for m in METRICS:
            ov=float(old[m]); nv=float(r[m]); c[f'Original_{m}']=ov; c[f'Fresh_{m}']=nv; c[f'Delta_{m}']=nv-ov
        c['ExactCoreMetricMatch']=all(c[f'Delta_{m}']==0.0 for m in METRICS); comps.append(c)
    write_csv(out/'stage2_comparison_to_original.csv',comps)
    means=[]
    for cond in ('B10','B20'):
        for pct in (0,100):
            g=[r for r in fresh if r['Condition']==cond and r['EvalDropoutPercent']==pct]
            def avg(k): return sum(float(r[k]) for r in g)/len(g)
            means.append({'Condition':cond,'TrainingDropoutPercent':10 if cond=='B10' else 20,'EvalDropoutPercent':pct,'MeanDestinationSuccess':avg('DestinationSuccess'),'MeanVehicleCollision':avg('VehicleCollision'),'MeanAnyCollision':avg('AnyCollision'),'MeanOffRoad':avg('OffRoad'),'MeanRouteCompletion':avg('RouteCompletion'),'MeanReward':avg('MeanReward'),'MeanEpisodeLength':avg('MeanEpisodeLength')})
    write_csv(out/'stage2_five_seed_means.csv',means)
    exact=sum(bool(c['ExactCoreMetricMatch']) for c in comps)
    summary={'status':'PASS','models':10,'evaluations':len(fresh),'episodes_per_evaluation':EPISODES,'total_episodes':len(fresh)*EPISODES,'validation_scenarios':[1000,1049],'reserved_final_test_used':False,'dropout_conditions_percent':[0,100],'exact_core_metric_matches':exact,'comparison_rows':len(comps),'fresh_five_seed_means':means,'output_directory':str(out)}
    write_json(out/'stage2_summary.json',summary)
    print('\n============================================'); print('STAGE 2 ENDPOINT REPRODUCTION COMPLETE'); print('============================================')
    print(f'Exact endpoint rows: {exact}/{len(comps)} (exact equality is not required)\n')
    for r in means: print(f'{r["Condition"]} eval {r["EvalDropoutPercent"]:3d}% | mean success={r["MeanDestinationSuccess"]:.1%} | offroad={r["MeanOffRoad"]:.1%} | route={r["MeanRouteCompletion"]:.1%}')
    print(f'\nFresh results:   {out/"stage2_fresh_endpoints.csv"}'); print(f'Comparison:      {out/"stage2_comparison_to_original.csv"}'); print(f'Five-seed means: {out/"stage2_five_seed_means.csv"}'); print(f'Summary:         {out/"stage2_summary.json"}')

if __name__=='__main__': main()
