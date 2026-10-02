import argparse,csv,json,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
RUNS={"B10":[f"b_lidar_burst3_p10_2m_s{i}" for i in range(5)],"B20":[f"b_lidar_burst3_p20_2m_s{i}" for i in range(5)]}
CONDS=("keep_1_2","keep_1_2_8","keep_0_1_2_8")
def rj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def wc(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
def one(root,py,fam,seed,run,cond,logdir):
    log=logdir/f'{fam}_s{seed}_{cond}.log'
    cmd=[str(py),str(root/'agent_b'/'evaluate_minimal_lane_features.py'),'--run',run,'--condition',cond,'--episodes','50']
    with log.open('w',encoding='utf-8') as h: p=subprocess.run(cmd,cwd=root,stdout=h,stderr=subprocess.STDOUT,text=True)
    if p.returncode: raise RuntimeError(f'{fam} seed {seed} {cond} failed; see {log}')
    saved=None
    for line in reversed(log.read_text(encoding='utf-8',errors='replace').splitlines()):
        if line.startswith('Validation saved: '): saved=Path(line.split('Validation saved: ',1)[1].strip()); break
    s=rj(saved/'summary.json')
    return {"Family":fam,"TrainingSeed":seed,"ModelRun":run,"Condition":cond,"KeepIndices":','.join(map(str,s['keep_indices'])),"Episodes":int(s['episodes']),"DestinationSuccess":float(s['success_rate']),"VehicleCollision":float(s['vehicle_collision_rate']),"AnyCollision":float(s['any_collision_rate']),"OffRoad":float(s['off_road_rate']),"RouteCompletion":float(s['mean_route_completion']),"MeanReward":float(s['mean_episode_reward']),"MeanEpisodeLength":float(s['mean_episode_length']),"SummaryPath":str(saved/'summary.json'),"LogPath":str(log)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args(); root=Path.cwd(); py=root/'.venv'/'Scripts'/'python.exe'
    for fam,runs in RUNS.items():
        for seed,run in enumerate(runs):
            m=rj(root/'results'/'agent_b'/run/'run.json')
            if m.get('status')!='complete' or m['splits']['validation']!=[1000,50]: raise RuntimeError(f'Preflight failed: {run}')
    out=root/'parallel_logs'/f"minimal_lane_features_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True,exist_ok=False)
    print('MINIMAL LANE-FEATURE DIAGNOSTIC PREFLIGHT PASS'); print('3 conditions x 10 models x 50 episodes = 1500 episodes'); print(f'Workers: {a.workers}'); print(f'Output: {out}\n')
    rows=[]; fails=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        fs={}
        for cond in CONDS:
            for fam,runs in RUNS.items():
                for seed,run in enumerate(runs): fs[pool.submit(one,root,py,fam,seed,run,cond,out)]=(cond,fam,seed)
        for f in as_completed(fs):
            cond,fam,seed=fs[f]
            try:
                r=f.result(); rows.append(r); print(f"PASS {cond:14s} | {fam} seed {seed} | success={r['DestinationSuccess']:.1%} | collision={r['VehicleCollision']:.1%} | offroad={r['OffRoad']:.1%} | route={r['RouteCompletion']:.1%}",flush=True)
            except Exception as e: fails.append({'Condition':cond,'Family':fam,'TrainingSeed':seed,'Error':str(e)}); print(f'FAIL {cond} | {fam} seed {seed} | {e}',flush=True)
    if fails: wc(out/'failures.csv',fails); raise RuntimeError('Some evaluations failed')
    rows.sort(key=lambda r:(r['Condition'],r['Family'],r['TrainingSeed'])); wc(out/'minimal_lane_seed_results.csv',rows)
    means=[]
    for cond in CONDS:
        for fam in ('B10','B20'):
            g=[r for r in rows if r['Condition']==cond and r['Family']==fam]
            avg=lambda k: sum(float(r[k]) for r in g)/len(g)
            means.append({'Condition':cond,'Family':fam,'MeanDestinationSuccess':avg('DestinationSuccess'),'MeanVehicleCollision':avg('VehicleCollision'),'MeanAnyCollision':avg('AnyCollision'),'MeanOffRoad':avg('OffRoad'),'MeanRouteCompletion':avg('RouteCompletion'),'MeanReward':avg('MeanReward'),'MeanEpisodeLength':avg('MeanEpisodeLength'),'Seeds':len(g)})
    wc(out/'minimal_lane_five_seed_means.csv',means)
    print('\n============================================'); print('MINIMAL LANE-FEATURE DIAGNOSTIC COMPLETE'); print('============================================'); print('Reference all 0:9: B10=50.4%, B20=50.0%')
    for cond in CONDS:
        print('\n'+cond)
        for m in [x for x in means if x['Condition']==cond]: print(f"  {m['Family']} | success={m['MeanDestinationSuccess']:.1%} | collision={m['MeanVehicleCollision']:.1%} | offroad={m['MeanOffRoad']:.1%} | route={m['MeanRouteCompletion']:.1%}")
    print(f"\nSeed results: {out/'minimal_lane_seed_results.csv'}"); print(f"Five-seed means: {out/'minimal_lane_five_seed_means.csv'}")
if __name__=='__main__': main()
