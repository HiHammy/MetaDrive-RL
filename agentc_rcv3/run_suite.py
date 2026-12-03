"""CLI orchestrator for immutable Agent C root-cause tests, plus separate opt-in training pilot."""
from __future__ import annotations
import argparse
import importlib.metadata as pkgmeta
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from .common import (ROOT,C_RESULTS,DIAGS,PRE_STEP,ensure_run,ensure_b,
                     read_json,write_json,sha,episode_seeds,seeds_from_string,
                     fresh_session,get_stamp,validate_name)

EXPECTED_TRAINER_SHA='c27f405909a3a886b9b9689b373885d1422dfbd99472916d4ed30c4e01546b30'


def validate_core(selected_seeds,all_weight_seeds,episodes):
    if not (ROOT/'agent_c'/'evaluate_agent_c.py').is_file():
        raise FileNotFoundError('Expected original agent_c/evaluate_agent_c.py')
    episode_seeds(episodes)
    versions={k:pkgmeta.version(k) for k in ['stable-baselines3','sb3-contrib','metadrive-simulator','gymnasium','torch','numpy']}
    if versions['stable-baselines3']!='2.5.0' or versions['sb3-contrib']!='2.5.0':
        raise RuntimeError('Required frozen SB3 and sb3-contrib versions: both 2.5.0')
    from agent_c.agent_c_config import ENV_CONFIG, SPLITS
    def validate_provenance(seed,d,md):
        if md.get('kind')!='agent_c_recurrent_ppo_lane12_v1':
            raise RuntimeError(f'C seed {seed} unexpected kind')
        if md.get('env_overrides')!=ENV_CONFIG or md.get('splits')!=SPLITS:
            raise RuntimeError(f'C seed {seed}: current env config/split not equal saved training config')
        for name, expected_hash in md.get('frozen_source_hashes',{}).items():
            if name not in ('agent_b_env.py','lane_state_dropout.py'):
                raise RuntimeError(f'C seed {seed}: unexpected shared-source hash name {name}')
            f=ROOT/'agent_b'/name
            if not f.is_file() or sha(f)!=expected_hash:
                raise RuntimeError(f'C seed {seed}: shared {name} source drift; do not run sim')
        if set(md.get('frozen_source_hashes',{}))!={'agent_b_env.py','lane_state_dropout.py'}:
            raise RuntimeError(f'C seed {seed}: missing frozen source hashes')
        for name in ('agent_c_config.py','agent_c_env.py'):
            saved=d/'source'/name
            current=ROOT/'agent_c'/name
            if not saved.is_file() or not current.is_file() or sha(saved)!=sha(current):
                raise RuntimeError(f'C seed {seed}: current {name} differs from exact saved training source')
        for k in ('stable-baselines3','sb3-contrib','metadrive-simulator','gymnasium'):
            if md.get('versions',{}).get(k)!=versions[k]:
                raise RuntimeError(f'C seed {seed}: version drift {k}; trained {md.get("versions",{}).get(k)}, installed {versions[k]}')
    check=[]
    for seed in all_weight_seeds:
        d,md,f=ensure_run(seed,'final')
        validate_provenance(seed,d,md)
        pre=d/'checkpoints'/f'agent_c_{PRE_STEP}_steps.zip'
        if not pre.is_file():raise FileNotFoundError(pre)
        check.append(seed)
    for seed in selected_seeds:
        cd,cm,cf=ensure_run(seed,'final')
        validate_provenance(seed,cd,cm)
        bd,bm,bf=ensure_b(seed)
        if cm['env_overrides']!=bm['env_overrides'] or cm['splits']!=bm['splits']:
            raise RuntimeError(f'B/C config/splits drift seed {seed}')
        if not bf.is_file():raise FileNotFoundError(bf)
    return {'versions':versions,'root':str(ROOT),'audit_seeds':check,'probe_seeds':selected_seeds,
            'episodes_per_condition':episodes,'validation_range':f'1000..{999+episodes}',
            'reserved_test':'2000..2099 — never accessed','training':'none in audit/bc/drift/all'}


def run_command(cmd,stdout_prefix='EXEC'):
    print(stdout_prefix+':',' '.join(str(x) for x in cmd),flush=True)
    subprocess.run(cmd,cwd=str(ROOT),check=True)


def stage(session,name,fn):
    manifest_path=session/'manifest.json'
    manifest=read_json(manifest_path)
    manifest['stages'][name]={'status':'running','started_utc':get_stamp()}
    write_json(manifest_path,manifest)
    try:
        fn()
        manifest=read_json(manifest_path)
        manifest['stages'][name]={'status':'complete','completed_utc':get_stamp()}
        write_json(manifest_path,manifest)
        print('STAGE COMPLETE',name,flush=True)
    except BaseException:
        manifest=read_json(manifest_path)
        manifest['stages'][name]={'status':'failed_or_interrupted','traceback':traceback.format_exc()}
        write_json(manifest_path,manifest)
        print('STAGE FAILED',name,'preserved partial outputs in',session,flush=True)
        raise


def evaluate_locked(run,checkpoint,fraction):
    from agent_c.agent_c_config import RESULTS
    d=Path(RESULTS)/validate_name(run)
    eval_dir=d/'evaluation_lane_state'
    before={p.resolve() for p in eval_dir.iterdir() if p.is_dir()} if eval_dir.is_dir() else set()
    cmd=[sys.executable,'-u','-m','agent_c.evaluate_agent_c',
         '--run',run,'--checkpoint',checkpoint,
         '--episodes','50','--dropout-fraction',str(fraction),
         '--dropout-seed-base','2000033']
    run_command(cmd,'VALIDATE')
    new=[p for p in eval_dir.iterdir() if p.is_dir() and p.resolve() not in before]
    if len(new)!=1:raise RuntimeError(f'Expected exactly one new evaluation folder under {eval_dir}; got {len(new)}')
    dest=new[0]
    meta=read_json(dest/'evaluation.json')
    summary=read_json(dest/'summary.json')
    if (meta.get('status')!='complete' or meta.get('scenario_seeds')!=list(range(1000,1050)) or
        abs(float(meta['lane_state_dropout']['target_decision_fraction'])-fraction)>1e-12 or
        Path(meta['checkpoint']).stem!=checkpoint):
        raise RuntimeError('Evaluator output failed split/condition/completeness validation')
    return {'run':run,'checkpoint':checkpoint,'dropout':fraction,
            'success_pct':100*float(summary['success_rate']),
            'route_pct':100*float(summary['mean_route_completion']),
            'offroad_pct':100*float(summary['off_road_rate']),
            'evaluated_scenarios':50,'evidence_directory':str(dest),
            'checkpoint_sha256':meta.get('checkpoint_sha256')}


def run_shortrollout(session,seed,steps):
    from .common import write_csv, C_NAME
    from .weight_audit import load_policy_weights
    src=ROOT/'agent_c'/'train_agent_c.py'
    if not src.is_file() or sha(src)!=EXPECTED_TRAINER_SHA:
        raise RuntimeError('Refusing to run new training: original trainer SHA256 does not match previously verified seed-0 source')
    if steps!=614_400 or steps%2048:
        raise ValueError('Pre-registered isolated pilot: exactly 614400 steps and n_steps=2048')
    if shutil.disk_usage(ROOT).free < 3*1024**3:
        raise RuntimeError('Require at least 3 GiB free disk space; n_steps=2048 may save ~300 checkpoints')
    baseline_dir,baseline_md,_=ensure_run(seed,'final')
    baseline_checkpoint=baseline_dir/'checkpoints'/'agent_c_634880_steps.zip'
    if not baseline_checkpoint.is_file():raise FileNotFoundError('Missing update-aligned baseline checkpoint '+str(baseline_checkpoint))
    run=validate_name(f'cdiag_rcv3_short2048_614400_s{seed}_{get_stamp().replace("T","")[:18]}')
    runpath=C_RESULTS/run
    if runpath.exists():raise FileExistsError('Refusing to overwrite '+str(runpath))
    intro={'note':'OPT-IN single-variable fresh-run pilot; NOT a late-instability isolation or full-budget fix',
           'seed':seed,'steps':steps,'n_steps':2048,'original_n_steps':20480,
           'batch_size':256,'n_epochs':10,'reference_checkpoint':str(baseline_checkpoint),
           'source_sha256':sha(src),'run':run,
           'checkpoint_cadence_warning':'Original trainer CheckpointCallback saves ~300 checkpoint ZIPs here; potentially hundreds of MB or more.'}
    write_json(session/'07_shortrollout_protocol.json',intro)
    cmd=[sys.executable,'-u','-m','agent_c.train_agent_c',
         '--run',run,'--seed',str(seed),'--steps',str(steps),
         '--n-steps','2048','--batch-size','256','--n-epochs','10',
         '--milestone-steps','20480']
    run_command(cmd,'FRESH TRAINING')
    md=read_json(runpath/'run.json')
    if md.get('status')!='complete' or md.get('actual_steps')!=steps or md['effective_ppo']['n_steps']!=2048:
        raise RuntimeError('Training metadata failed validity check; refusing to evaluate')
    original=C_NAME.format(seed)
    comparisons=[]
    for r,ckpt in [(original,'agent_c_634880_steps'),(run,'final')]:
        for frac in [0.,.3]:
            comparisons.append(evaluate_locked(r,ckpt,frac))
            write_csv(session/'08_shortrollout_50scenario_comparison.csv',comparisons)
    write_json(session/'08_shortrollout_summary.json',{
       'protocol':intro,'outcomes':comparisons,
       'interpretation_limit':'This changes rollout collection/update frequency while holding nominal total environment steps and other configured knobs constant; it does NOT isolate truncated BPTT as a mechanism and is one training seed only.'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['preflight','audit','bc','drift','all','shortrollout'],default='all')
    p.add_argument('--seeds',default='0,4,10,17',help='probe seeds, default includes seed 0 improved by final update and 4/10/17 degraded')
    p.add_argument('--weight-seeds',default='0-19',help='weight-audit seeds, default all 20')
    p.add_argument('--episodes',type=int,default=5,help='scenarios per seed/condition for read-only probes; 1-50')
    p.add_argument('--session',default=None,help='existing diagnostic session folder for additional stage; no need normally')
    p.add_argument('--train-seed',type=int,default=0)
    p.add_argument('--train-steps',type=int,default=614400)
    a=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():
        raise RuntimeError(f'Run from project root {ROOT} (current {Path.cwd()})')
    seeds=seeds_from_string(a.seeds);wseeds=seeds_from_string(a.weight_seeds)
    if a.mode=='shortrollout' and a.train_seed not in seeds:
        # Probe seed selection must not inadvertently block an independently requested training seed.
        if a.train_seed not in range(20):raise ValueError('Training seed must be 0..19')
    require_probe=seeds if a.mode in ('all','bc','drift') else []
    require_weights=wseeds if a.mode in ('all','audit') else []
    preflight=validate_core(require_probe,require_weights,a.episodes)
    print('PREFLIGHT PASS:',json.dumps(preflight,indent=2),flush=True)
    if a.mode=='preflight':return
    if a.session:
        s=Path(a.session).resolve()
        if not s.is_dir() or s.parent.resolve()!=DIAGS.resolve() or not s.name.startswith('rootcause_v3_'):
            raise ValueError('Only a directly contained existing rootcause_v3_ session can be used')
        if not (s/'manifest.json').is_file():raise RuntimeError('Not an existing v3 session')
    else:
        s=fresh_session()
        write_json(s/'manifest.json',{
            'project_root':str(ROOT),'created_utc':get_stamp(),
            'suite':'agentc_rcv3','suite_source_sha256':{f.name:sha(f) for f in Path(__file__).resolve().parent.glob('*.py')},
            'preflight':preflight,'stages':{},
            'no_reserved_final_test':'true','original_models_mutated':False})
    print('OUTPUT SESSION:',s,flush=True)
    py=sys.executable
    if a.mode in ('audit','all'):
        stage(s,'01_weight_change_audit',lambda:run_command([py,'-u','-m','agentc_rcv3.weight_audit','--out',str(s),'--seeds',a.weight_seeds]))
    if a.mode in ('bc','all'):
        stage(s,'02_feedforward_recurrent_action_control',lambda:run_command([py,'-u','-m','agentc_rcv3.action_probe','--mode','bc','--out',str(s),'--seeds',a.seeds,'--episodes',str(a.episodes)]))
    if a.mode in ('drift','all'):
        stage(s,'03_final_update_fixed_history_action_drift',lambda:run_command([py,'-u','-m','agentc_rcv3.action_probe','--mode','drift','--out',str(s),'--seeds',a.seeds,'--episodes',str(a.episodes)]))
    if a.mode=='shortrollout':
        stage(s,'04_optional_short_rollout_fresh_training',lambda:run_shortrollout(s,a.train_seed,a.train_steps))
    print('COMPLETE. Results in',s,flush=True)
    print('Upload manifest.json and numbered CSV/JSON outputs (or zip session folder).',flush=True)

if __name__=='__main__':main()
