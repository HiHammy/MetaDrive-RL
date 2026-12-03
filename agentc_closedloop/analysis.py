"""Paired pre/post analysis, original-evaluator parity, compact evidence export."""
from __future__ import annotations
import csv
import gzip
import json
import math
import statistics
import zipfile
from pathlib import Path

from .provenance import read_json,save_json,sha,PRE,POST
from .engine import paths


def write_csv(path,rows):
    rows=list(rows)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        path.write_text('no_rows\n',encoding='utf-8')
        return
    headers=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(path.suffix+'.partial')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers)
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def rows_csv_gz(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def numeric(row,key):
    val=row.get(key)
    if val is None or val=='':return None
    return float(val)


def dist(a,b,which='pre'):
    x=numeric(a,f'world_x_{which}_m'); y=numeric(a,f'world_y_{which}_m')
    z=numeric(b,f'world_x_{which}_m'); w=numeric(b,f'world_y_{which}_m')
    if None in (x,y,z,w):return None
    return math.hypot(x-z,y-w)


def other_difference(a,b,key):
    x=numeric(a,key);y=numeric(b,key)
    if x is None or y is None:return None
    return abs(x-y)


def first_over(series,limit):
    return next((i+1 for i,x in enumerate(series) if x is not None and x>limit),None)


def metric_label(rec):
    if rec['success']:return 'success'
    if rec['offroad']:return 'offroad'
    if rec['crash_vehicle']:return 'crash_vehicle'
    if rec['any_collision']:return 'other_collision'
    if rec['truncated']:return 'truncated'
    return 'other_failure'


def find_reference(folder,checkpoint_sha,checkpoint_name,fraction):
    base=Path(folder)/'evaluation_lane_state'
    if not base.is_dir():return None
    matches=[]
    for p in base.iterdir():
        try:
            if not p.is_dir() or not (p/'evaluation.json').is_file() or not (p/'episodes.csv').is_file():continue
            md=read_json(p/'evaluation.json')
            if md.get('status')!='complete':continue
            if md.get('checkpoint_sha256')!=checkpoint_sha:continue
            if Path(md.get('checkpoint','')).stem!=checkpoint_name:continue
            if abs(float(md.get('lane_state_dropout',{}).get('target_decision_fraction',-1))-fraction)>1e-9:continue
            if not str(md.get('lstm_handling','')).startswith('state=None and episode_start=True'):continue
            with (p/'episodes.csv').open(encoding='utf-8-sig',newline='') as f:
                data={int(r['scenario_seed']):r for r in csv.DictReader(f)}
            matches.append((p,data))
        except (ValueError,KeyError,OSError,TypeError):continue
    matches.sort(key=lambda x:x[0].stat().st_mtime,reverse=True)
    return matches[0] if matches else None


def ref_bool(value):return str(value).strip().lower() in ('true','1')


def analyze(session,manifest,require_complete=True):
    plan=manifest['locked_plan']
    selected=plan['seeds'];scenarios=plan['scenario_seeds'];run_map={r['seed']:r for r in plan['runs']}
    pairs=[];episodes=[];parity=[]
    all_complete=True
    for seed in selected:
        meta=run_map[seed]
        for fraction in (0.0,0.3):
            for variant in ('pre','final'):
                expected_hash=meta['pre_sha256'] if variant=='pre' else meta['post_sha256']
                checkpoint=PRE if variant=='pre' else POST
                ref=find_reference(meta['folder'],expected_hash,checkpoint,fraction)
                for sc in scenarios:
                    trace_path,record_path=paths(session,seed,fraction,variant,sc)
                    if not (trace_path.is_file() and record_path.is_file()):
                        all_complete=False;continue
                    rec=read_json(record_path)
                    if (rec.get('status')!='complete' or rec.get('checkpoint_sha256')!=expected_hash or
                        rec.get('seed')!=seed or rec.get('scenario')!=sc or rec.get('dropout')!=fraction or
                        rec.get('variant')!=variant or rec.get('trace_sha256')!=sha(trace_path)):
                        raise RuntimeError('Provenance mismatch or corrupted episode output: '+str(record_path))
                    episodes.append(rec)
                    if ref is None or sc not in ref[1]:
                        parity.append({'seed':seed,'dropout':fraction,'variant':variant,'scenario':sc,
                                       'status':'reference_unavailable','reference_folder':str(ref[0]) if ref else None})
                    else:
                        original=ref[1][sc]
                        checks=(rec['success']==int(ref_bool(original['success'])) and
                            rec['offroad']==int(ref_bool(original['out_of_road'])) and
                            rec['crash_vehicle']==int(ref_bool(original['crash_vehicle'])) and
                            rec['steps']==int(float(original['episode_length'])) and
                            abs(rec['route_fraction']-float(original['route_completion']))<=1e-5)
                        if not checks:
                            raise RuntimeError(f'Original evaluator parity FAILURE seed={seed} dropout={fraction} '
                                               f'checkpoint={variant} scenario={sc}; invalidates this comparison')
                        parity.append({'seed':seed,'dropout':fraction,'variant':variant,'scenario':sc,
                                       'status':'pass','reference_folder':str(ref[0])})
            for sc in scenarios:
                prefile,prejson=paths(session,seed,fraction,'pre',sc)
                postfile,postjson=paths(session,seed,fraction,'final',sc)
                if not all(p.is_file() for p in (prefile,prejson,postfile,postjson)):
                    all_complete=False;continue
                a=read_json(prejson);b=read_json(postjson)
                ar=rows_csv_gz(prefile);br=rows_csv_gz(postfile)
                if a.get('initial_policy_observation_sha256')!=b.get('initial_policy_observation_sha256'):
                    raise RuntimeError(f'INITIAL-OBSERVATION PARITY FAILURE seed={seed} scenario={sc} p={fraction}: '
                                       'before either policy acted, policy-visible observations differed')
                if len(ar)!=a['steps'] or len(br)!=b['steps']:
                    raise RuntimeError('Trace length mismatch with episode metadata')
                initial=dist(ar[0],br[0],which='pre')
                init_speed=other_difference(ar[0],br[0],'speed_pre_kmh')
                if initial is None or initial>0.01 or init_speed is None or init_speed>0.1:
                    raise RuntimeError(f'INITIAL-STATE PARITY FAILURE seed {seed} scenario {sc} p={fraction}: '
                                       f'position difference {initial}m speed difference {init_speed}km/h; '
                                       'cannot attribute differences to checkpoint alone')
                n=min(len(ar),len(br))
                ast=[abs(numeric(ar[i],'steer')-numeric(br[i],'steer')) for i in range(n)]
                ath=[abs(numeric(ar[i],'throttle_brake')-numeric(br[i],'throttle_brake')) for i in range(n)]
                positions=[dist(ar[i],br[i],which='pre') for i in range(n)]
                speed=[other_difference(ar[i],br[i],'speed_pre_kmh') for i in range(n)]
                lateral=[other_difference(ar[i],br[i],'lane_lateral_pre_m') for i in range(n)]
                row={
                    'training_seed':seed,'scenario_seed':sc,'dropout':fraction,
                    'pre_steps':a['steps'],'post_steps':b['steps'],'common_steps':n,
                    'pre_success':a['success'],'post_success':b['success'],
                    'outcome':('regressed' if a['success'] and not b['success'] else
                               'rescued' if b['success'] and not a['success'] else
                               'both_success' if a['success'] and b['success'] else 'both_fail'),
                    'pre_termination':metric_label(a),'post_termination':metric_label(b),
                    'pre_route_pct':100*a['route_fraction'],
                    'post_route_pct':100*b['route_fraction'],
                    'route_delta_pp':100*(b['route_fraction']-a['route_fraction']),
                    'pre_reward':a['reward'],'post_reward':b['reward'],
                    'pre_dropout_realized_pct':100*a['dropout_actual_fraction'],
                    'post_dropout_realized_pct':100*b['dropout_actual_fraction'],
                    'initial_world_distance_m':initial,
                    'mean_abs_steering_delta_on_common_steps':statistics.mean(ast),
                    'max_abs_steering_delta_on_common_steps':max(ast),
                    'mean_abs_throttle_delta_on_common_steps':statistics.mean(ath),
                    'max_distance_m_common':max(x for x in positions if x is not None),
                    'first_steer_delta_gt0p01_t':first_over(ast,0.01),
                    'first_steer_delta_gt0p05_t':first_over(ast,0.05),
                    'first_steer_delta_gt0p10_t':first_over(ast,0.10),
                    'first_distance_gt0p1m_t':first_over(positions,0.1),
                    'first_distance_gt1m_t':first_over(positions,1.0),
                    'first_distance_gt5m_t':first_over(positions,5.0),
                    'first_speed_gt5kmh_t':first_over(speed,5.0),
                    'first_lane_lateral_gt0p5m_t':first_over(lateral,0.5),
                    'pre_trace':str(prefile.relative_to(session)),
                    'post_trace':str(postfile.relative_to(session)),
                }
                pairs.append(row)
    if require_complete and not all_complete:
        raise RuntimeError(f'Session incomplete: {len(pairs)} paired scenarios found; run --mode run --resume-latest')
    seed_summary=[]
    for seed in selected:
        for fraction in (0.0,0.3):
            sub=[r for r in pairs if r['training_seed']==seed and r['dropout']==fraction]
            if not sub:continue
            seed_summary.append({
               'training_seed':seed,'dropout':fraction,'completed_pairs':len(sub),
               'pre_success_pct':100*statistics.mean(r['pre_success'] for r in sub),
               'post_success_pct':100*statistics.mean(r['post_success'] for r in sub),
               'success_delta_pp':100*statistics.mean(r['post_success']-r['pre_success'] for r in sub),
               'pre_route_pct':statistics.mean(r['pre_route_pct'] for r in sub),
               'post_route_pct':statistics.mean(r['post_route_pct'] for r in sub),
               'route_delta_pp':statistics.mean(r['route_delta_pp'] for r in sub),
               'regressed_count':sum(r['outcome']=='regressed' for r in sub),
               'rescued_count':sum(r['outcome']=='rescued' for r in sub),
               'both_fail_count':sum(r['outcome']=='both_fail' for r in sub),
               'both_success_count':sum(r['outcome']=='both_success' for r in sub),
               'mean_abs_steering_delta':statistics.mean(r['mean_abs_steering_delta_on_common_steps'] for r in sub),
               'mean_max_position_separation_m':statistics.mean(r['max_distance_m_common'] for r in sub),
            })
    # Trace samples: top 5 route losses per training seed/dropout, including known regressions.
    windows=[]
    for seed in selected:
        for fraction in (0.0,.3):
            ordered=sorted((r for r in pairs if r['training_seed']==seed and r['dropout']==fraction),
                           key=lambda r:(r['outcome']!='regressed',r['route_delta_pp']))[:5]
            for pair in ordered:
                sc=pair['scenario_seed']
                patha,_=paths(session,seed,fraction,'pre',sc)
                pathb,_=paths(session,seed,fraction,'final',sc)
                a,b=rows_csv_gz(patha),rows_csv_gz(pathb)
                threshold=pair['first_distance_gt1m_t'] or pair['first_distance_gt0p1m_t']
                sel=set(range(1,min(12,min(len(a),len(b)))+1))
                if threshold:
                    sel.update(range(max(1,threshold-5),min(max(len(a),len(b)),threshold+10)+1))
                for length in (len(a),len(b)):
                    sel.update(range(max(1,length-10),length+1))
                for t in sorted(sel):
                    x=a[t-1] if t<=len(a) else None
                    y=b[t-1] if t<=len(b) else None
                    windows.append({
                      'seed':seed,'dropout':fraction,'scenario':sc,'t':t,
                      'outcome':pair['outcome'],'route_delta_pp':pair['route_delta_pp'],
                      'pre_steer':numeric(x,'steer') if x else None,
                      'post_steer':numeric(y,'steer') if y else None,
                      'pre_speed_kmh':numeric(x,'speed_pre_kmh') if x else None,
                      'post_speed_kmh':numeric(y,'speed_pre_kmh') if y else None,
                      'pre_lane_lateral_m':numeric(x,'lane_lateral_pre_m') if x else None,
                      'post_lane_lateral_m':numeric(y,'lane_lateral_pre_m') if y else None,
                      'position_separation_m':dist(x,y) if x and y else None,
                      'pre_route_post_step':numeric(x,'route_completion_post') if x else None,
                      'post_route_post_step':numeric(y,'route_completion_post') if y else None,
                    })
    write_csv(session/'01_paired_trajectory_summary.csv',pairs)
    write_csv(session/'02_seed_50episode_summary.csv',seed_summary)
    write_csv(session/'03_original_evaluator_parity.csv',parity)
    write_csv(session/'04_failure_event_windows.csv',windows)
    overview={'complete':all_complete,'scenario_pairs':len(pairs),'episodes':len(episodes),
              'pre_final_checkpoints_are_saved_same_training_seed':True,
              'parity_pass_count':sum(x['status']=='pass' for x in parity),
              'parity_unavailable_count':sum(x['status']=='reference_unavailable' for x in parity),
              'initial_state_mismatch_count':0,
              'seed_condition_summary':seed_summary,
              'interpretation':[
                  'This is an independent closed-loop pre-vs-final evaluation on identical initial scenario seeds.',
                  'After actions differ, later world states, observations, and traffic interactions can also differ.',
                  'First divergence thresholds are exploratory operational thresholds, not statistical significance tests.',
                  'Navigation reference lane coordinates may switch segments and are not guaranteed continuous.',
                  'Observation indices 1 and 2 can naturally equal 0.5; masked_sentinel_proxy is NOT a true dropout indicator.',
                  'Only the original validation split 1000..1049 was accessed; the reserved test split 2000..2099 remains untouched.',
                  'A trajectory difference may explain how performance diverged, but does not by itself identify why PPO learned the difference.'
              ]}
    save_json(session/'05_analysis.json',overview)
    return overview


def export_small(session):
    fname=session/'AgentC_ClosedLoop_V4_Results_SHARE.zip'
    include=['manifest.json','01_paired_trajectory_summary.csv','02_seed_50episode_summary.csv',
             '03_original_evaluator_parity.csv','04_failure_event_windows.csv','05_analysis.json']
    with zipfile.ZipFile(fname,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in include:
            p=session/name
            if p.is_file():z.write(p,arcname=name)
    return fname
