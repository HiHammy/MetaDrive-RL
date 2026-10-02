"""Full 10-run nearby-vehicle ablation batch."""
import argparse,csv,json,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
RUNS={'B10':[f'b_lidar_burst3_p10_2m_s{i}' for i in range(5)],'B20':[f'b_lidar_burst3_p20_2m_s{i}' for i in range(5)]}
def rj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def wc(p,rows):
    with Path(p).open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def runone(root,py,cond,seed,run,logdir):
    log=logdir/f'{cond}_s{seed}.log'; cmd=[str(py),str(root/'agent_b'/'evaluate_nearby_vehicle_ablation.py'),'--run',run,'--episodes','50']
    with log.open('w',encoding='utf-8') as h: p=subprocess.run(cmd,cwd=root,stdout=h,stderr=subprocess.STDOUT,text=True)
    if p.returncode: raise RuntimeError(f'failed; see {log}')
    txt=log.read_text(encoding='utf-8',errors='replace'); saved=None
    for line in reversed(txt.splitlines()):
        if line.startswith('Validation saved: '): saved=Path(line.split('Validation saved: ',1)[1].strip()); break
    if saved is None: raise RuntimeError('output path not found')
    s=rj(saved/'summary.json')
    return {'Condition':cond,'TrainingSeed':seed,'ModelRun':run,'Ablation':'nearby_vehicle_19_35_zero','Episodes':int(s['episodes']),
            'DestinationSuccess':float(s['success_rate']),'VehicleCollision':float(s['vehicle_collision_rate']),
            'AnyCollision':float(s['any_collision_rate']),'OffRoad':float(s['off_road_rate']),
            'RouteCompletion':float(s['mean_route_completion']),'MeanReward':float(s['mean_episode_reward']),
            'MeanEpisodeLength':float(s['mean_episode_length']),'SummaryPath':str(saved/'summary.json'),'LogPath':str(log)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args(); root=Path.cwd(); py=root/'.venv'/'Scripts'/'python.exe'
    for cond,runs in RUNS.items():
        for seed,run in enumerate(runs):
            rd=root/'results'/'agent_b'/run; m=rj(rd/'run.json')
            if m.get('status')!='complete' or m['splits']['validation']!=[1000,50] or not (rd/'checkpoints'/'final.zip').is_file():
                raise RuntimeError(f'Preflight failed: {run}')
    out=root/'parallel_logs'/f"nearby19_35_ablation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"; out.mkdir(parents=True,exist_ok=False)
    print('FULL NEARBY-VEHICLE ABLATION PREFLIGHT PASS'); print('Mask: 19:35 = 0 | 0:19 preserved | 35:275 raw LiDAR preserved'); print('10 models x 50 episodes = 500 total episodes'); print(f'Workers: {a.workers}'); print(f'Output: {out}\n')
    rows=[]; fails=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(runone,root,py,c,s,r,out):(c,s) for c,runs in RUNS.items() for s,r in enumerate(runs)}
        for f in as_completed(fs):
            c,s=fs[f]
            try:
                row=f.result(); rows.append(row); print(f"PASS {c} seed {s} | success={row['DestinationSuccess']:.1%} | offroad={row['OffRoad']:.1%} | route={row['RouteCompletion']:.1%}",flush=True)
            except Exception as e: fails.append({'Condition':c,'TrainingSeed':s,'Error':str(e)}); print(f'FAIL {c} seed {s} | {e}',flush=True)
    if fails: wc(out/'failures.csv',fails); raise RuntimeError(f'{len(fails)} runs failed')
    rows.sort(key=lambda x:(x['Condition'],x['TrainingSeed'])); wc(out/'nearby19_35_seed_results.csv',rows)
    means=[]
    for c in ('B10','B20'):
        g=[r for r in rows if r['Condition']==c]; avg=lambda k: sum(float(r[k]) for r in g)/len(g)
        means.append({'Condition':c,'Ablation':'nearby_vehicle_19_35_zero','MeanDestinationSuccess':avg('DestinationSuccess'),
                      'MeanVehicleCollision':avg('VehicleCollision'),'MeanAnyCollision':avg('AnyCollision'),'MeanOffRoad':avg('OffRoad'),
                      'MeanRouteCompletion':avg('RouteCompletion'),'MeanReward':avg('MeanReward'),'MeanEpisodeLength':avg('MeanEpisodeLength'),'Seeds':len(g)})
    wc(out/'nearby19_35_five_seed_means.csv',means)
    print('\n============================================'); print('NEARBY-VEHICLE ABLATION COMPLETE'); print('============================================')
    for m in means: print(f"{m['Condition']} | success={m['MeanDestinationSuccess']:.1%} | offroad={m['MeanOffRoad']:.1%} | route={m['MeanRouteCompletion']:.1%}")
    print(f"\nSeed results: {out/'nearby19_35_seed_results.csv'}"); print(f"Five-seed means: {out/'nearby19_35_five_seed_means.csv'}")
if __name__=='__main__': main()
