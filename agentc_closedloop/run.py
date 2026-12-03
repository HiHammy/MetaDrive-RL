"""Agent C V4: diagnostic-only pre/post closed-loop trajectory experiment.

Run from C:\\Projects\\MetaDriveRL as a module. Original Agent C policies
are loaded for inference ONLY. No training, mutation, or held-out test access.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import traceback

from .provenance import (ROOT,DIAGNOSTICS,PRE,POST,prepare,parse_seeds,scenario_seeds,
                         save_json,read_json,validate_resume,fresh_session,
                         existing_session,latest_session,now)


def report_status(path,manifest,summary):
    manifest['status']='complete'
    manifest['completed_utc']=now()
    manifest['analysis_summary']={'paired_scenarios':summary['scenario_pairs'],
        'total_policy_episodes':summary['episodes'],
        'reference_parity_pass':summary['parity_pass_count'],
        'reference_parity_unavailable':summary['parity_unavailable_count']}
    save_json(path/'manifest.json',manifest)


def select_session(args,plan):
    if args.session and args.resume_latest:raise ValueError('Use --session OR --resume-latest')
    if args.session:
        session=existing_session(args.session)
        manifest=read_json(session/'manifest.json')
        validate_resume(plan,manifest['locked_plan'])
        return session,manifest
    if args.resume_latest:
        session=latest_session()
        manifest=read_json(session/'manifest.json')
        validate_resume(plan,manifest['locked_plan'])
        return session,manifest
    session=fresh_session()
    manifest={'suite':'agentc_closedloop_v4','status':'created','created_utc':now(),
              'locked_plan':plan,'training':'NEVER; read-only evaluation only',
              'split':'VALIDATION 1000..1049; reserved final test 2000..2099 NEVER accessed',
              'warning':'The two policies have matched initial conditions but diverge in their state distributions after different actions.'}
    save_json(session/'manifest.json',manifest)
    return session,manifest


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('preflight','smoke','run','analyze','export'),default='run')
    p.add_argument('--seeds',default='0,4,10,17',help='Original Agent C training seeds, 0..19')
    p.add_argument('--episodes',type=int,default=50,help='Validation scenarios 1000 onward; 1..50 only')
    p.add_argument('--session',help='Existing session directory NAME, not a path')
    p.add_argument('--resume-latest',action='store_true',help='Resume latest V4 session only if locked plan matches')
    args=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():
        raise RuntimeError(f'Run from C:\\Projects\\MetaDriveRL (project root {ROOT})')
    seeds=parse_seeds(args.seeds)
    episodes=args.episodes
    if args.mode=='smoke':
        if args.resume_latest or args.session:raise ValueError('Smoke creates a new isolated 2-scenario session; no resume')
        seeds=[0];episodes=2
    scenario_seeds(episodes)
    if args.mode in ('analyze','export'):
        session=existing_session(args.session) if args.session else latest_session()
        manifest=read_json(session/'manifest.json')
        if manifest.get('suite')!='agentc_closedloop_v4':raise ValueError('Not a V4 session')
        from .analysis import analyze,export_small
        if args.mode=='analyze':
            summary=analyze(session,manifest,require_complete=False)
            print(f'ANALYSIS: {summary["scenario_pairs"]} paired scenarios; complete={summary["complete"]}',flush=True)
        else:
            summary=analyze(session,manifest,require_complete=False)
            zipped=export_small(session)
            print('SHARE ZIP:',zipped,flush=True)
        print('SESSION:',session,flush=True)
        return
    plan=prepare(seeds,episodes)
    if args.mode=='preflight':
        print('PREFLIGHT PASS:',json.dumps({'training_seeds':seeds,'validation_scenarios':f'1000..{999+episodes}',
              'policy_rollouts':len(seeds)*episodes*4,
              'versions':plan['runs'][0]['versions'],'checkpoint_sha_verified':True,
              'train_model_mutation':False,'heldout_test':'not accessed'},indent=2),flush=True)
        return
    session,manifest=select_session(args,plan)
    print('SESSION:',session,flush=True)
    print(f'PLAN: {len(seeds)} original training seeds x {episodes} validation scenarios x '
          'two observation conditions x pre/final checkpoints = '
          f'{len(seeds)*episodes*4} independently simulated episodes.',flush=True)
    manifest['status']='running'
    save_json(session/'manifest.json',manifest)
    from .engine import run_policy_batch
    try:
        for seed in seeds:
            meta=next(x for x in plan['runs'] if x['seed']==seed)
            for fraction in (0.0,0.30):
                for variant in ('pre','final'):
                    print(f'START: seed {seed:02} dropout={fraction:.0%} checkpoint={variant}',flush=True)
                    job=run_policy_batch(session,meta,fraction,variant,plan['scenario_seeds'])
                    print('DONE:',json.dumps(job),flush=True)
            from .analysis import analyze
            analysis=analyze(session,manifest,require_complete=False)
            print(f'ANALYSIS: {analysis["scenario_pairs"]} pairs complete',flush=True)
        from .analysis import analyze,export_small
        analysis=analyze(session,manifest,require_complete=True)
        report_status(session,manifest,analysis)
        zipped=export_small(session)
        print('\nCOMPLETE: all closed-loop trajectories saved under',session,flush=True)
        print('SHARE ZIP:',zipped,flush=True)
    except BaseException:
        fresh=read_json(session/'manifest.json')
        fresh['status']='interrupted_or_failed'
        fresh['last_error']=traceback.format_exc()
        save_json(session/'manifest.json',fresh)
        print('INCOMPLETE. Saved progress under',session,flush=True)
        raise


if __name__=='__main__':run()
