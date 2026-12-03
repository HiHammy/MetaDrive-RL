"""Controlled, independently simulated pre/post RecurrentPPO episodes.

Each policy drives MetaDrive separately. No cross-policy teacher forcing; no training.
"""
from __future__ import annotations
import csv
import gzip
import math
import os
import hashlib
from pathlib import Path
import numpy as np

from .provenance import (EVENTS, DROP_SEED_BASE, PRE, POST, sha, save_json,
                         read_json, scenario_seeds)

FIELDS=[
 't','scenario_seed','world_x_pre_m','world_y_pre_m','speed_pre_kmh',
 'heading_pre_rad','lane_lateral_pre_m','lane_reference_pre',
 'right_boundary_observation','heading_error_observation',
 'speed_observation','lateral_observation','masked_sentinel_proxy',
 'steer','throttle_brake','actor_lstm_state_l2',
 'reward','cumulative_reward','world_x_post_m','world_y_post_m',
 'speed_post_kmh','heading_post_rad','lane_lateral_post_m','lane_reference_post',
 'route_completion_post','terminated','truncated','arrive_dest','out_of_road',
 'crash_vehicle','crash_object','crash_sidewalk','crash_human','crash_building'
]


def finite(x, label):
    v=float(x)
    if not math.isfinite(v):raise RuntimeError(f'Nonfinite {label}')
    return v


def current_state(env, required=True):
    """Read diagnostics-only ego state; never feed these back into the policy.
    Lane local coordinates are optional and use current reference lane (changing lane
    segments may make this metric discontinuous). World position and speed required.
    """
    base=env.unwrapped
    veh=getattr(base,'vehicle',None)
    if veh is None:
        if required:raise RuntimeError('MetaDrive env.unwrapped.vehicle unavailable; cannot measure trajectories')
        return dict(x=None,y=None,speed_kmh=None,heading=None,lateral=None,lane_source='vehicle_unavailable')
    pos=getattr(veh,'position',None)
    speed=getattr(veh,'speed_km_h',None)
    if pos is None or speed is None:
        if required:raise RuntimeError('Expected MetaDrive vehicle.position and speed_km_h not available')
        return dict(x=None,y=None,speed_kmh=None,heading=None,lateral=None,lane_source='vehicle_measurement_unavailable')
    pos=np.asarray(pos,dtype=float).reshape(-1)
    if len(pos)<2:raise RuntimeError('Unexpected vehicle.position shape')
    x,y=finite(pos[0],'world x'),finite(pos[1],'world y')
    s=finite(speed,'speed_km_h')
    heading=getattr(veh,'heading_theta',None)
    if heading is not None:
        heading=finite(heading,'heading_theta')
    lateral=None
    lane_source='unavailable'
    try:
        nav=getattr(veh,'navigation',None)
        lanes=getattr(nav,'current_ref_lanes',None)
        if lanes:
            lane=lanes[0]
            if hasattr(lane,'local_coordinates'):
                coords=lane.local_coordinates(tuple(pos[:2]))
                lateral=finite(coords[1],'lane lateral coordinate')
                lane_source='navigation.current_ref_lanes[0].local_coordinates'
    except (AttributeError,TypeError,ValueError,IndexError):
        pass
    return dict(x=x,y=y,speed_kmh=s,heading=heading,lateral=lateral,lane_source=lane_source)


def check_actor_state(state):
    # Verified sb3-contrib 2.5.0 public predict() returns actor (hidden,cell) arrays.
    if not isinstance(state,(tuple,list)) or len(state)!=2:
        raise RuntimeError('Unexpected RecurrentPPO state return format; expected (h,c)')
    a,b=(np.asarray(x,dtype=np.float64) for x in state)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1]!=1 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise RuntimeError('Invalid/nonfinite public actor LSTM state')
    return finite(np.sqrt(np.sum(a*a)+np.sum(b*b)),'actor state L2')


def make_env(metadata,dropout):
    from agent_b.agent_b_env import AgentBMetaDriveEnv
    from agent_b.lane_state_dropout import LaneStateBurstDropout
    conf=dict(metadata['env_config'])
    conf.update(start_seed=1000,num_scenarios=50)
    env=LaneStateBurstDropout(AgentBMetaDriveEnv(conf),target_fraction=float(dropout),
                             burst_length=3,rng_seed=DROP_SEED_BASE,mask_value=0.5)
    if tuple(env.observation_space.shape)!=(275,) or tuple(env.action_space.shape)!=(2,):
        env.close()
        raise RuntimeError('Expected original 275-input / 2-action policy interface')
    return env


def paths(session,seed,fraction,variant,scenario):
    short='p00' if fraction==0 else 'p30'
    stem=f's{seed:02d}_{short}_{variant}_sc{scenario}'
    return (session/'traces'/f'{stem}.csv.gz',session/'episodes'/f'{stem}.json')


def run_one(env,model,seed,scenario,dropout,variant,meta,session):
    if scenario not in scenario_seeds(50):raise ValueError('Reserved or unexpected scenario')
    source_hash=meta['pre_sha256'] if variant=='pre' else meta['post_sha256']
    trace_path,rec_path=paths(session,seed,dropout,variant,scenario)
    if rec_path.is_file() and trace_path.is_file():
        record=read_json(rec_path)
        if (record.get('status')=='complete' and record.get('checkpoint_sha256')==source_hash and
            record.get('seed')==seed and record.get('scenario')==scenario and
            record.get('dropout')==dropout and sha(trace_path)==record.get('trace_sha256')):
            return record,True
        raise RuntimeError('Existing episode results do not match locked experiment; refusing overwrite: '+str(rec_path))
    if rec_path.exists() or trace_path.exists():
        raise RuntimeError('Partial episode files exist; preserve for inspection before retrying: '+str(trace_path))
    trace_path.parent.mkdir(parents=True,exist_ok=True)
    rec_path.parent.mkdir(parents=True,exist_ok=True)
    temp=trace_path.with_name(trace_path.name+'.partial')
    # Exactly replicate original evaluator's per-scenario dropout random seed reset.
    env.rng=np.random.default_rng(DROP_SEED_BASE+scenario)
    env.rng_seed=DROP_SEED_BASE+scenario
    before_stats=env.statistics()
    obs,_=env.reset(seed=scenario)
    state=None
    flags={k:False for k in EVENTS}
    reward_total=0.0
    lens=0
    first_pose=None
    first_obs_hash=None
    lane_sources=set()
    try:
        with gzip.open(temp,'wt',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            for t in range(1,int(meta['horizon'])+1):
                o=np.asarray(obs,dtype=np.float64).reshape(-1)
                if o.shape!=(275,) or not np.isfinite(o).all():
                    raise RuntimeError(f'Invalid policy observation on seed={seed} scenario={scenario} t={t}')
                curr=current_state(env,required=True)
                lane_sources.add(curr['lane_source'])
                if first_pose is None:
                    first_pose=(curr['x'],curr['y'])
                    first_obs_hash=hashlib.sha256(o.tobytes()).hexdigest()
                action,state=model.predict(obs,state=state,
                                            episode_start=np.array([t==1],dtype=bool),
                                            deterministic=True)
                a=np.asarray(action,dtype=float).reshape(-1)
                if a.shape!=(2,) or not np.isfinite(a).all() or np.any(abs(a)>1.00001):
                    raise RuntimeError(f'Invalid action on seed={seed} scenario={scenario} t={t}: {a}')
                hidden=check_actor_state(state)
                nextobs,reward,done,truncated,info=env.step(a)
                after=current_state(env,required=not(done or truncated))
                lane_sources.add(after['lane_source'])
                reward_total+=finite(reward,'reward')
                for k in EVENTS:flags[k]=flags[k] or bool(info.get(k,False))
                row={
                  't':t,'scenario_seed':scenario,
                  'world_x_pre_m':curr['x'],'world_y_pre_m':curr['y'],
                  'speed_pre_kmh':curr['speed_kmh'],'heading_pre_rad':curr['heading'],
                  'lane_lateral_pre_m':curr['lateral'],'lane_reference_pre':curr['lane_source'],
                  'right_boundary_observation':float(o[1]),
                  'heading_error_observation':float(o[2]),
                  'speed_observation':float(o[3]),'lateral_observation':float(o[8]),
                  'masked_sentinel_proxy':int(abs(o[1]-.5)<1e-8 and abs(o[2]-.5)<1e-8),
                  'steer':finite(a[0],'steer'),'throttle_brake':finite(a[1],'throttle_brake'),
                  'actor_lstm_state_l2':hidden,
                  'reward':float(reward),'cumulative_reward':reward_total,
                  'world_x_post_m':after['x'],'world_y_post_m':after['y'],
                  'speed_post_kmh':after['speed_kmh'],'heading_post_rad':after['heading'],
                  'lane_lateral_post_m':after['lateral'],'lane_reference_post':after['lane_source'],
                  'route_completion_post':info.get('route_completion'),
                  'terminated':int(bool(done)),'truncated':int(bool(truncated)),
                  'arrive_dest':int(bool(info.get('arrive_dest',False))),
                  'out_of_road':int(bool(info.get('out_of_road',False))),
                  'crash_vehicle':int(bool(info.get('crash_vehicle',False))),
                  'crash_object':int(bool(info.get('crash_object',False))),
                  'crash_sidewalk':int(bool(info.get('crash_sidewalk',False))),
                  'crash_human':int(bool(info.get('crash_human',False))),
                  'crash_building':int(bool(info.get('crash_building',False)))
                }
                writer.writerow(row)
                lens=t
                if done or truncated:
                    if 'route_completion' not in info:raise RuntimeError('No terminal route_completion')
                    break
                obs=nextobs
            else:raise RuntimeError('Episode did not terminate within original frozen horizon')
        after_stats=env.statistics()
        decisions=int(after_stats['actual_policy_decisions']-before_stats['actual_policy_decisions'])
        masked=int(after_stats['actual_masked_decisions']-before_stats['actual_masked_decisions'])
        if decisions!=lens or masked<0 or masked>decisions:
            raise RuntimeError(f'Dropout accounting failure: decisions={decisions} masked={masked} length={lens}')
        record={'status':'complete','seed':seed,'scenario':scenario,'dropout':dropout,
                'checkpoint_name':PRE if variant=='pre' else POST,
                'variant':variant,'checkpoint_sha256':source_hash,'steps':lens,
                'success':int(bool(info.get('arrive_dest',False))),
                'offroad':int(flags['out_of_road']),
                'crash_vehicle':int(flags['crash_vehicle']),
                'any_collision':int(any(flags[x] for x in EVENTS if x.startswith('crash_'))),
                'route_fraction':float(info['route_completion']),
                'reward':reward_total,'truncated':int(bool(truncated)),
                'dropout_decisions':decisions,'dropout_masked':masked,
                'dropout_actual_fraction':masked/decisions,
                'initial_world_x_m':first_pose[0],'initial_world_y_m':first_pose[1],
                'initial_policy_observation_sha256':first_obs_hash,
                'lane_sources':sorted(lane_sources),
                'trace_file':str(trace_path.relative_to(session))}
        os.replace(temp,trace_path)
        record['trace_sha256']=sha(trace_path)
        save_json(rec_path,record)
        return record,False
    except BaseException:
        if temp.exists():temp.unlink()
        raise


def run_policy_batch(session,meta,dropout,variant,scenarios):
    from sb3_contrib import RecurrentPPO
    seed=meta['seed']
    checkpoint=meta['pre_checkpoint'] if variant=='pre' else meta['post_checkpoint']
    model=RecurrentPPO.load(checkpoint,device='cpu')
    if tuple(model.observation_space.shape)!=(275,) or tuple(model.action_space.shape)!=(2,):
        raise RuntimeError('Recurrent checkpoint observation/action shape mismatch')
    env=make_env(meta,dropout)
    completed=0
    skipped=0
    try:
        for scenario in scenarios:
            record,was_skip=run_one(env,model,seed,scenario,dropout,variant,meta,session)
            completed+=1
            skipped+=int(was_skip)
            if completed==1 or completed%10==0 or completed==len(scenarios):
                print(f'  seed {seed:02d} {variant} dropout={dropout:.0%} '
                      f'{completed}/{len(scenarios)} scenarios; skipped={skipped}',flush=True)
    finally:
        env.close()
    return {'seed':seed,'dropout':dropout,'variant':variant,
            'completed':completed,'skipped':skipped}
