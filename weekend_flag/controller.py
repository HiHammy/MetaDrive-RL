"""Standalone, no-overwrite exploratory missingness-flag queue: 5 B then 5 C.

Commands (from project root):
  .\.venv\Scripts\python.exe -m weekend_flag.controller --check
  .\.venv\Scripts\python.exe -m weekend_flag.controller --run
  .\.venv\Scripts\python.exe -m weekend_flag.controller --status
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.metadata as pkgmeta, json, os, platform, subprocess, sys, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / 'weekend_flag'
QUEUE = ROOT / 'results' / 'exp_flag276_weekend_v1'
LOCK = QUEUE / 'controller.lock'
STATE = QUEUE / 'state.json'
EVENTS = QUEUE / 'events.jsonl'
SEEDS = tuple(range(5))
STEPS = 2_007_040
RUN_NAMES = {'B':'b_flag276_lane12_burst3_p30_2m_s{}', 'C':'c_flag276_lstm64_lane12_burst3_p30_2m_s{}'}
BASE_DIR = {'B':'agent_b','C':'agent_c'}
EXPECTED_B_SHA = '8a78ea8dbc76c01d1e7213abc698d1e8171288cc0edb9184bafa0da9e74edef9'
EXPECTED_C_SHA = 'c27f405909a3a886b9b9689b373885d1422dfbd99472916d4ed30c4e01546b30'

def sha(file):
    h=hashlib.sha256()
    with Path(file).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def save(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n',encoding='utf8')
    tmp.replace(p)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')

def log_event(event,**kw):
    record={'at_utc':now(),'event':event,**kw}
    QUEUE.mkdir(parents=True,exist_ok=True)
    with EVENTS.open('a',encoding='utf8') as fh: fh.write(json.dumps(record,default=str)+'\n')
    save(STATE,record)
    print(json.dumps(record,default=str),flush=True)

def run_dir(agent,seed):
    return ROOT/'results'/BASE_DIR[agent]/RUN_NAMES[agent].format(seed)

def original_b():
    return load(ROOT/'frozen'/'agent_b_lane12_v1'/'runs'/'b_lane12_burst3_p30_2m_s0'/'run.json')

def original_c():
    return load(ROOT/'results'/'agent_c'/'c_lane12_lstm64_burst3_p30_2m_s0'/'run.json')

def trained(agent,seed):
    directory=run_dir(agent,seed)
    if not directory.exists(): return False
    require(directory.is_dir(),f'Unexpected file where run directory should be: {directory}')
    m=directory/'run.json'
    require(m.is_file(),f'Existing unfinished run, no run.json. Cannot overwrite: {directory}')
    r=load(m)
    require(r.get('status')=='complete',f'Existing run not complete; never overwrite: {directory}, status={r.get("status")}')
    require(r.get('actual_steps')==STEPS,f'Wrong actual steps: {directory}')
    require((directory/'checkpoints'/'final.zip').is_file(),f'Missing final policy checkpoint: {directory}')
    require(r.get('missingness_flag',{}).get('index')==275, f'Missing 276th-feature provenance: {directory}')
    require(r.get('missingness_flag',{}).get('enabled') is True,f'Availability flag missing: {directory}')
    if agent=='B':
        require(r.get('seed')==seed and r.get('kind')=='refined_lane_state_controlled_flag276',f'B provenance mismatch: {directory}')
        original=original_b()
        for k in ('env_overrides','splits','ppo'):
            require(r.get(k)==original.get(k),f'Original recipe changed in B ({k}): {directory}')
        d=r.get('lane_state_dropout',{})
        require(d.get('type')=='paired_lane_state_burst_with_flag',f'B dropout marker missing: {directory}')
        require(d.get('independent_rng_seed')==1000033+seed,f'B dropout RNG mismatch: {directory}')
        require(d.get('masked_indices')==[1,2] and d.get('mask_value')==0.5 and d.get('burst_length_decisions')==3 and d.get('target_decision_fraction')==.30,f'B dropout recipe mismatch: {directory}')
        observed=d.get('actual_masked_fraction')
    else:
        require(r.get('training_seed')==seed and r.get('kind')=='agent_c_recurrent_ppo_lane12_flag276',f'C provenance mismatch: {directory}')
        orig=original_c()
        for k in ('env_overrides','splits','effective_ppo'):
            require(r.get(k)==orig.get(k),f'Original C recipe changed ({k}): {directory}')
        d=r.get('lane_state_dropout',{})
        require(d.get('indices')==[1,2] and d.get('mask_value')==.5 and d.get('burst_length')==3 and d.get('target_fraction')==.3,f'C dropout mismatch: {directory}')
        require(r.get('dropout_seed')==1000033+seed,f'C dropout RNG mismatch: {directory}')
        observed=r.get('dropout_observed',{}).get('actual_masked_fraction')
    require(observed is not None and abs(observed-.30)<=.035,f'Observed dropout implausible: {directory}: {observed}')
    return True

def validated(agent,seed):
    folder=run_dir(agent,seed)/'evaluation_lane_state'
    if not folder.exists(): return False
    if not folder.is_dir(): raise RuntimeError(f'Expected evaluation directory: {folder}')
    ok=[]
    for path in folder.iterdir():
        if not path.is_dir(): continue
        j=path/'summary.json'; e=path/'evaluation.json'; csvfile=path/'episodes.csv'
        if not (j.is_file() and e.is_file() and csvfile.is_file()): continue
        try:
            s=load(j); record=load(e)
            if (s.get('episodes')==50 and record.get('status')=='complete'
                and s.get('missingness_flag_diagnostics',{}).get('observed_policy_decisions',0)>0
                and abs(s.get('lane_state_dropout',{}).get('target_decision_fraction',-1)-.30)<1e-12
                and (path/'true_vs_inserted_sample.csv').is_file()):
                ok.append(path)
        except (ValueError,TypeError,KeyError): pass
    require(len(ok)<=1,f'Multiple complete flag evaluations: {ok} (manual review required)')
    return ok[0] if ok else False

def smoke(label, cmd, cwd):
    env=os.environ.copy(); env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    p=subprocess.run(cmd,cwd=str(cwd),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,errors='replace',timeout=140)
    require(p.returncode==0 and 'usage:' in p.stdout.lower(),f'{label} import/CLI smoke FAILED exit={p.returncode}\nstdout={p.stdout[-2500:]}\nstderr={p.stderr[-4000:]}')

def preflight():
    require(platform.system()=='Windows','Run the queue only on the Windows MetaDriveRL machine')
    py=ROOT/'.venv'/'Scripts'/'python.exe'
    require(py.is_file(),f'Python executable not found: {py}')
    require((ROOT/'weekend_flag'/'__init__.py').is_file(),'weekend_flag package not installed at project root')
    require(not (PKG/'queue.py').exists(),'Unsafe queue.py would shadow the standard-library module')
    manifest=load(PKG/'SHA256_MANIFEST.json')
    for name, expected in manifest['files'].items():
        path=PKG/name
        require(path.is_file() and sha(path)==expected,f'Package file changed or missing: {path}')
    b=ROOT/'agent_b'; c=ROOT/'agent_c'
    require(sha(b/'train_agent_b_lane_state.py')==EXPECTED_B_SHA,'Original B trainer is not the captured reference. Refusing to mix recipes')
    require(sha(c/'train_agent_c.py')==EXPECTED_C_SHA,'Original C trainer is not the captured reference. Refusing to mix recipes')
    frozen=ROOT/'frozen'/'agent_b_lane12_v1'/'active_refined_source'
    for name in ('train_agent_b_lane_state.py','agent_b_config.py','agent_b_env.py','lane_state_dropout.py','evaluate_agent_b_lane_state.py'):
        require((b/name).is_file() and (frozen/name).is_file(),f'Missing frozen/active B source: {name}')
        require(sha(b/name)==sha(frozen/name),f'Active B source drift from frozen: {name}')
    for seed in (0,1):
        for name in ('train_agent_c.py','agent_c_config.py','agent_c_env.py'):
            path=ROOT/'results'/'agent_c'/f'c_lane12_lstm64_burst3_p30_2m_s{seed}'/'source'/name
            require(path.is_file() and sha(path)==sha(c/name),f'Agent C original source drift: {name}, seed {seed}')
    b0,c0=original_b(),original_c()
    require(b0.get('actual_steps')==c0.get('actual_steps')==STEPS,'Original B/C budgets not identical')
    require(b0['env_overrides']==c0['env_overrides'] and b0['splits']==c0['splits'],'Original B/C environment drift')
    # B's historical run.json did not record sb3-contrib because B is
    # feedforward PPO. Use C's recorded version when present, otherwise the
    # exact 2.5.0 version required by the frozen RecurrentPPO trainer.
    bversions=b0.get('versions',{}).get('packages',{})
    cversions=c0.get('versions',{}).get('packages',{})
    for name in ('stable-baselines3','sb3-contrib','gymnasium','metadrive-simulator'):
        old=bversions.get(name) or cversions.get(name)
        if name=='sb3-contrib' and old is None:
            old='2.5.0'  # explicit requirement in train_c_flag.py
        require(old is not None,f'No historical version reference for {name}; refusing to train')
        new=pkgmeta.version(name)
        require(new.split('+')[0]==old.split('+')[0],f'Package version differs from frozen reference: {name} {old} -> {new}')
    for label,mod,cwd in (('B train','train_b_flag',b),('C train','train_c_flag',ROOT),('B eval','eval_b_flag',b),('C eval','eval_c_flag',ROOT)):
        smoke(label,[str(py),'-m',f'weekend_flag.{mod}','--help'],cwd)
    for agent in ('B','C'):
        for seed in SEEDS:
            if run_dir(agent,seed).exists():
                trained(agent,seed)
                validated(agent,seed)
    return {'training_seeds':list(SEEDS),'agents':['B','C'],'concurrency':5,'steps_per_run':STEPS,
            'observation_dim':276,'masked_indices':[1,2],'replacement_value':.5,
            'mask_fraction':.30,'burst_length':3,'validation_scenarios':[1000,1049],
            'reserved_test_scenarios':[2000,2099],
            'planned_runs':sum(not run_dir(a,s).exists() for a in ('B','C') for s in SEEDS)}

def worker(agent,seed,phase):
    py=str(ROOT/'.venv'/'Scripts'/'python.exe')
    run=RUN_NAMES[agent].format(seed)
    mod=f'weekend_flag.{"train" if phase=="train" else "eval"}_{agent.lower()}_flag'
    cmd=[py,'-u','-m',mod,'--run',run]
    if phase=='train':
        cmd+=['--seed',str(seed),'--steps',str(2_000_000 if agent=='B' else STEPS)]
        if agent=='C': cmd+=['--n-steps','20480','--batch-size','256','--n-epochs','10','--milestone-steps','20480']
    else:
        cmd+=['--checkpoint','final','--episodes','50','--dropout-fraction','0.30']
    cwd=ROOT/'agent_b' if agent=='B' else ROOT
    return cmd,cwd

def launch(agent,seed,phase):
    cmd,cwd=worker(agent,seed,phase)
    path=QUEUE/f'{phase}_{agent.lower()}_s{seed}'
    require(not path.exists(),f'Queue logs already exist, refusing to overwrite: {path}')
    path.mkdir(parents=True,exist_ok=False)
    save(path/'command.json',{'cmd':cmd[1:],'cwd':str(cwd),'at_utc':now()})
    env=os.environ.copy(); env.update(PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    with (path/'stdout.log').open('wb') as out,(path/'stderr.log').open('wb') as err:
        p=subprocess.Popen(cmd,cwd=str(cwd),stdout=out,stderr=err,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    log_event('started',agent=agent,phase=phase,seed=seed,pid=p.pid)
    return p

def batch(agent,phase):
    pending=[]
    for seed in SEEDS:
        if phase=='train':
            if trained(agent,seed): log_event('skip-trained',agent=agent,seed=seed); continue
        else:
            require(trained(agent,seed),f'Cannot validate untrained {agent}{seed}')
            if validated(agent,seed): log_event('skip-validated',agent=agent,seed=seed); continue
        pending.append((seed,launch(agent,seed,phase)))
        if phase=='validate':
            # Evaluate one at a time to limit memory; training starts all five together.
            await_processes(agent,phase,pending); pending=[]
    if pending: await_processes(agent,phase,pending)

def await_processes(agent,phase,pending):
    errors=[]
    for seed,p in pending:
        rc=p.wait()
        log_event('finished-process',agent=agent,phase=phase,seed=seed,exit_code=rc)
        if rc!=0: errors.append(f'{agent}{seed} {phase} failed with exit code {rc}'); continue
        try:
            if phase=='train': require(trained(agent,seed),f'{agent}{seed} training verification failed')
            else: require(validated(agent,seed),f'{agent}{seed} validation verification failed')
            log_event('verified',agent=agent,phase=phase,seed=seed)
        except Exception as exc: errors.append(str(exc))
    if errors: raise RuntimeError('; '.join(errors))

def consolidate():
    rows=[]
    for a in ('B','C'):
        for seed in SEEDS:
            path=validated(a,seed)
            require(path,f'Missing validation {a}{seed}')
            s=load(path/'summary.json')
            d=s['missingness_flag_diagnostics']
            rows.append({'agent':a,'seed':seed,'episodes':s['episodes'],'success_pct':s['success_rate']*100,
                        'route_pct':s['mean_route_completion']*100,'vehicle_collision_pct':s['vehicle_collision_rate']*100,
                        'offroad_pct':s['off_road_rate']*100,
                        'actual_masked_pct':s['lane_state_dropout']['actual_masked_fraction']*100,
                        'true_index1_near_half_pct':d['true_index_1_near_0p5_fraction']*100,
                        'true_index2_near_half_pct':d['true_index_2_near_0p5_fraction']*100,
                        'masked_mean_absolute_error':d['masked_mean_absolute_replacement_error'],
                        'summary_file':str(path/'summary.json')})
    dst=QUEUE/'Flag276_10Run_Summary.csv'
    with dst.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    log_event('RESULTS-SAVED',path=str(dst),rows=len(rows))
    # Visualization is optional and must not jeopardize finished training or validation.
    for a in ('B','C'):
        trace=validated(a,0)/'true_vs_inserted_sample.csv'
        try:
            p=subprocess.run([str(ROOT/'.venv'/'Scripts'/'python.exe'),'-m','weekend_flag.plot_trace',str(trace)],cwd=str(ROOT),capture_output=True,text=True,timeout=90)
            log_event('plot',agent=a,exit_code=p.returncode,message=p.stdout[-600:]+p.stderr[-600:])
        except Exception as ex: log_event('plot-skipped',agent=a,error=str(ex))

def run():
    QUEUE.mkdir(parents=True,exist_ok=True)
    try:
        fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Controller lock exists: {LOCK}; inspect running PID before modifying')
    with os.fdopen(fd,'w',encoding='utf8') as fh: fh.write(f'PID {os.getpid()} {now()}\n')
    try:
        check=preflight()
        save(QUEUE/'preflight.json',check)
        log_event('PREFLIGHT-PASS',**check)
        for agent in ('B','C'):
            log_event('batch-start',agent=agent,seeds=list(SEEDS),max_parallel=5)
            batch(agent,'train')
            batch(agent,'validate')
            log_event('batch-validated',agent=agent,seeds=list(SEEDS))
        consolidate()
        log_event('ALL-DONE',models=10,notes='Exploratory flag comparison; original 40-model study untouched')
    except BaseException as e:
        log_event('STOPPED-ERROR',message=repr(e),traceback=traceback.format_exc())
        raise
    finally:
        LOCK.unlink(missing_ok=True)

def status():
    print('Queue lock:',LOCK.exists())
    if LOCK.exists(): print(LOCK.read_text(encoding='utf8').strip())
    if STATE.is_file(): print('Last event:',json.dumps(load(STATE),indent=2))
    else: print('No queue events yet')
    for agent in ('B','C'):
        for s in SEEDS:
            runfolder=run_dir(agent,s)
            if not runfolder.exists(): print(f'{agent}{s}: queued'); continue
            try:
                r=load(runfolder/'run.json')
                if r.get('status')=='complete':
                    val=validated(agent,s)
                    print(f'{agent}{s}: trained, '+('validated' if val else 'validation pending'))
                else:
                    ck=runfolder/'checkpoints'
                    latest=sorted(ck.glob(f'agent_{agent.lower()}_*_steps.zip'),key=lambda p:p.stat().st_mtime) if ck.exists() else []
                    checkpoint=latest[-1].name if latest else 'no checkpoint yet'
                    print(f'{agent}{s}: {r.get("status")} / {checkpoint}')
            except Exception as ex: print(f'{agent}{s}: WARNING {ex}')
    print('Logs:',QUEUE)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    grp=p.add_mutually_exclusive_group(required=True)
    grp.add_argument('--check',action='store_true')
    grp.add_argument('--run',action='store_true')
    grp.add_argument('--status',action='store_true')
    args=p.parse_args()
    if args.check:
        print(json.dumps(preflight(),indent=2))
        print('PREFLIGHT PASS. No training initiated.')
    elif args.status: status()
    else: run()
if __name__=='__main__': main()
