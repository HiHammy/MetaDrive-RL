"""Tests C+D. Independent PPO vs RecurrentPPO B/C action controls; final PPO update fixed-history counterfactual.

IMPORTANT: A teacher-forced alternative policy never controls the vehicle; its actions
are predictions on the exact same observations visited by the reference policy.
Thus its counterfactual output has no observed success/reward interpretation.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import math
import statistics
import numpy as np

from .common import (ensure_run,ensure_b,episode_seeds,seeds_from_string,
                     write_csv,write_json,read_json,sha,mean_or_none)


def check_actor_state(s):
    """sb3-contrib 2.5.0's *public predict* returns (actor_hidden, actor_cell).
    Its internal RNNStates(pi=..., vf=...) is NOT the public return format.
    """
    if not isinstance(s,(tuple,list)) or len(s)!=2:
        raise RuntimeError('Unexpected RecurrentPPO public predict state: expected (h,c) tuple')
    h,c=(np.asarray(x,dtype=np.float64) for x in s)
    if h.ndim!=3 or c.ndim!=3 or h.shape!=c.shape or h.shape[1]!=1:
        raise RuntimeError(f'Unexpected actor hidden/cell shapes: {h.shape} vs {c.shape}')
    if not (np.isfinite(h).all() and np.isfinite(c).all()):
        raise FloatingPointError('Nonfinite actor LSTM hidden/cell state')
    return float(np.sqrt(np.square(h).sum()+np.square(c).sum()))


def action_predict(model, obs, state, first, recurrent):
    if recurrent:
        act,state=model.predict(obs,state=state,
                                episode_start=np.array([bool(first)],dtype=bool),
                                deterministic=True)
        norm=check_actor_state(state)
    else:
        act,_=model.predict(obs,deterministic=True)
        norm=None
    a=np.asarray(act,dtype=np.float64).reshape(-1)
    if a.shape!=(2,) or not np.isfinite(a).all():
        raise RuntimeError(f'Invalid action shape/nonfinite for {model}: {a}')
    if np.any(np.abs(a)>1.00001):raise RuntimeError('Policy action exceeded expected normalized [-1,1] range')
    return a,state,norm


def make_env(md,fraction):
    from agent_b.agent_b_env import AgentBMetaDriveEnv
    from agent_b.lane_state_dropout import LaneStateBurstDropout
    env_conf=dict(md['env_overrides'])
    env_conf.update(start_seed=1000,num_scenarios=50)
    if int(env_conf.get('horizon',0))<1:raise RuntimeError('Missing positive original horizon')
    env=LaneStateBurstDropout(AgentBMetaDriveEnv(env_conf),
                             target_fraction=float(fraction),burst_length=3,
                             rng_seed=2_000_033,mask_value=0.5)
    if env.observation_space.shape!=(275,) or env.action_space.shape!=(2,):
        env.close()
        raise RuntimeError('Expected original 275-feature / 2-action environment')
    return env,env_conf['horizon']


def simulate_episode(env,scenario_seed,horizon,reference,reference_recurrent,
                     contrast=None,contrast_recurrent=True):
    """Run one controlled env episode; optionally teacher-force another policy on its observations."""
    seed=int(scenario_seed)
    if seed not in range(1000,1050):raise ValueError('Only 1000..1049 validation scenarios permitted')
    env.rng=np.random.default_rng(2_000_033+seed)
    env.rng_seed=2_000_033+seed
    obs,_=env.reset(seed=seed)
    ref_state=None;other_state=None
    total_reward=0.;ref_steer=[];ref_thr=[];ref_hidden=[]
    alt_steer=[];alt_thr=[];alt_hidden=[]
    diffs=[]; masked_proxy=0
    for t in range(1,int(horizon)+1):
        o=np.asarray(obs).reshape(-1)
        if o.shape!=(275,) or not np.isfinite(o).all():
            raise RuntimeError(f'Invalid 275-dimensional observation on scenario {seed}, step {t}')
        # Only a sentinel proxy, NOT an authoritative dropout event flag.
        if np.isclose(o[1],.5,rtol=0,atol=1e-8) and np.isclose(o[2],.5,rtol=0,atol=1e-8):
            masked_proxy+=1
        ref_a,ref_state,ref_h=action_predict(reference,obs,ref_state,t==1,reference_recurrent)
        ref_steer.append(float(ref_a[0]));ref_thr.append(float(ref_a[1]))
        if ref_h is not None:ref_hidden.append(ref_h)
        if contrast is not None:
            alt_a,other_state,alt_h=action_predict(contrast,obs,other_state,t==1,contrast_recurrent)
            alt_steer.append(float(alt_a[0]));alt_thr.append(float(alt_a[1]))
            if alt_h is not None:alt_hidden.append(alt_h)
            diffs.append((float(abs(ref_a[0]-alt_a[0])),float(abs(ref_a[1]-alt_a[1]))))
        obs,reward,terminated,truncated,info=env.step(ref_a)
        total_reward+=float(reward)
        if terminated or truncated:
            if 'route_completion' not in info:raise RuntimeError('Missing route_completion at end of episode')
            n=t
            row={
                'scenario_seed':seed,'steps':n,'reference_success':int(bool(info.get('arrive_dest',False))),
                'reference_route_pct':100*float(info['route_completion']),
                'reference_offroad':int(bool(info.get('out_of_road',False))),
                'reference_crash_vehicle':int(bool(info.get('crash_vehicle',False))),
                'reference_reward':total_reward,
                'reference_mean_steer':statistics.mean(ref_steer),
                'reference_steer_abs_gt095_frac':sum(abs(x)>.95 for x in ref_steer)/n,
                'reference_mean_throttle':statistics.mean(ref_thr),
                'reference_throttle_pos_gt095_frac':sum(x>.95 for x in ref_thr)/n,
                'reference_actor_hidden_l2_mean':mean_or_none(ref_hidden),
                'reference_actor_hidden_l2_max':max(ref_hidden) if ref_hidden else None,
                'sentinel_proxy_count_not_true_dropout':masked_proxy,
            }
            if contrast is not None:
                row.update({
                   'comparison_teacher_forced':True,
                   'alt_mean_throttle':statistics.mean(alt_thr),
                   'alt_throttle_pos_gt095_frac':sum(x>.95 for x in alt_thr)/n,
                   'mean_abs_delta_steer':statistics.mean(x for x,y in diffs),
                   'mean_abs_delta_throttle':statistics.mean(y for x,y in diffs),
                   'fraction_abs_delta_steer_gt0p10':sum(x>.1 for x,y in diffs)/n,
                   'fraction_any_action_delta_gt0p25':sum(max(x,y)>.25 for x,y in diffs)/n,
                   'fraction_steering_sign_flip_nontrivial':sum(abs(a)>.1 and abs(b)>.1 and a*b<0 for a,b in zip(ref_steer,alt_steer))/n,
                   'alt_actor_hidden_l2_mean':mean_or_none(alt_hidden),
                   'alt_actor_hidden_l2_max':max(alt_hidden) if alt_hidden else None,
                })
            return row
    raise RuntimeError(f'Validation scenario {seed} did not terminate within original horizon={horizon}')


def find_original_evaluator_parity(run_dir,checkpoint_sha,fraction,n):
    """Find a *normal-memory* original evaluator record covering the probe scenarios.

    Excludes per-decision reset diagnostics. Fail if the available records disagree
    on the original evaluator result for a given scenario.
    """
    root=run_dir/'evaluation_lane_state'
    candidates=[]
    if not root.is_dir():return None
    for folder in root.iterdir():
        if not folder.is_dir() or 'RESET' in folder.name.upper():continue
        ep=folder/'evaluation.json'
        rowsfile=folder/'episodes.csv'
        if not ep.is_file() or not rowsfile.is_file():continue
        try:
            md=read_json(ep)
            if (md.get('status')!='complete' or md.get('checkpoint_sha256')!=checkpoint_sha or
                Path(md.get('checkpoint','')).stem!='final' or
                abs(float(md.get('lane_state_dropout',{}).get('target_decision_fraction',-1))-fraction)>1e-9 or
                not str(md.get('lstm_handling','')).startswith('state=None and episode_start=True')):
                continue
            with rowsfile.open(encoding='utf-8-sig',newline='') as f:
                records=list(csv.DictReader(f))
            reference={int(r['scenario_seed']):r for r in records}
            if all(x in reference for x in episode_seeds(n)):
                candidates.append((folder,reference))
        except (KeyError,TypeError,ValueError,OSError):continue
    if not candidates:return None
    candidates.sort(key=lambda t:t[0].stat().st_mtime,reverse=True)
    return candidates[0]


def assert_original_eval_parity(run_dir,checkpoint_sha,fraction,group):
    """Strong validation: independent probe must match saved authoritative evaluator rows."""
    found=find_original_evaluator_parity(run_dir,checkpoint_sha,fraction,len(group))
    if found is None:
        return {'status':'reference_unavailable','reference_dir':None,
                'checked_scenarios':0,'note':'No comparable normal-memory original evaluator found; no parity claim'}
    folder,ref=found
    for x in group:
        r=ref[x['scenario_seed']]
        def true(v):return str(v).strip().lower() in ('true','1')
        if int(x['reference_success'])!=int(true(r['success'])):
            raise RuntimeError(f'Original-evaluator parity FAIL seed {x["scenario_seed"]}: success')
        if int(x['reference_offroad'])!=int(true(r['out_of_road'])):
            raise RuntimeError(f'Original-evaluator parity FAIL seed {x["scenario_seed"]}: offroad')
        if int(x['steps'])!=int(float(r['episode_length'])):
            raise RuntimeError(f'Original-evaluator parity FAIL seed {x["scenario_seed"]}: episode length')
        if abs(float(x['reference_route_pct'])/100-float(r['route_completion']))>1e-5:
            raise RuntimeError(f'Original-evaluator parity FAIL seed {x["scenario_seed"]}: route completion')
    return {'status':'pass','reference_dir':str(folder),
            'checked_scenarios':len(group),
            'note':'Deterministic B/C probe reproduced original C evaluator success/offroad/length/route exactly within numerical tolerance'}


def run_action_controls(out,seeds,episodes):
    from stable_baselines3 import PPO
    from sb3_contrib import RecurrentPPO
    out=Path(out)
    rows=[];summaries=[];parities=[]
    for seed in seeds:
        c_d,c_md,c_z=ensure_run(seed,'final')
        b_d,b_md,b_z=ensure_b(seed)
        if c_md['env_overrides']!=b_md['env_overrides']:
            raise RuntimeError(f'B/C seed {seed} underlying env config mismatch')
        if c_md['splits']!=b_md['splits']:
            raise RuntimeError(f'B/C seed {seed} split mismatch')
        for label,z,md,recurrent in [('B',b_z,b_md,False),('C',c_z,c_md,True)]:
            model=RecurrentPPO.load(str(z),device='cpu') if recurrent else PPO.load(str(z),device='cpu')
            if model.observation_space.shape!=(275,) or model.action_space.shape!=(2,):
                raise RuntimeError(f'{label} model observation/action space mismatch')
            for fraction in [0.,.30]:
                env,horizon=make_env(md,fraction)
                group=[]
                try:
                    for scenario_seed in episode_seeds(episodes):
                        row=simulate_episode(env,scenario_seed,horizon,model,recurrent)
                        row.update({'seed':seed,'agent':label,'dropout_fraction':fraction,
                                    'checkpoint_sha256':sha(z)})
                        rows.append(row);group.append(row)
                        write_csv(out/'03_BC_action_episodes.csv',rows)
                    summary={'seed':seed,'agent':label,'dropout_fraction':fraction,'episodes':len(group),
                             'success_pct':100*statistics.mean(x['reference_success'] for x in group),
                             'route_pct':statistics.mean(x['reference_route_pct'] for x in group),
                             'offroad_pct':100*statistics.mean(x['reference_offroad'] for x in group),
                             'throttle_saturation_pct_weighted':100*sum(x['reference_throttle_pos_gt095_frac']*x['steps'] for x in group)/sum(x['steps'] for x in group),
                             'steer_saturation_pct_weighted':100*sum(x['reference_steer_abs_gt095_frac']*x['steps'] for x in group)/sum(x['steps'] for x in group),
                             'actor_hidden_l2_max':max(x['reference_actor_hidden_l2_max'] for x in group) if recurrent else None}
                    if label=='C':
                        parity=assert_original_eval_parity(c_d,sha(c_z),fraction,group)
                        parity.update({'seed':seed,'agent':label,'dropout_fraction':fraction})
                        parities.append(parity)
                        write_csv(out/'07_validation_parity.csv',parities)
                        print('VALIDATION PARITY',f'seed={seed:02}',f'dropout={fraction:.0%}',
                              parity['status'],f'checked={parity["checked_scenarios"]}',flush=True)
                    summaries.append(summary)
                    write_csv(out/'04_BC_action_summary.csv',summaries)
                    print('BC CONTROL',f'seed={seed:02}',label,f'dropout={fraction:.0%}',
                          f'success={summary["success_pct"]:.1f}%',
                          f'throttle>0.95={summary["throttle_saturation_pct_weighted"]:.1f}%',flush=True)
                finally:
                    env.close()
    return summaries


def run_teacher_forcing(out,seeds,episodes):
    from sb3_contrib import RecurrentPPO
    out=Path(out)
    rows=[];summaries=[]
    for seed in seeds:
        d,md,pre=ensure_run(seed,'agent_c_2007040_steps')
        post=d/'checkpoints'/'final.zip'
        if not post.is_file():raise FileNotFoundError(post)
        pretrained=RecurrentPPO.load(str(pre),device='cpu')
        posttrained=RecurrentPPO.load(str(post),device='cpu')
        for direction,ref,other in [('pre_drives',pretrained,posttrained),
                                     ('final_drives',posttrained,pretrained)]:
            for fraction in [0.,.30]:
                env,horizon=make_env(md,fraction)
                group=[]
                try:
                    for scen in episode_seeds(episodes):
                        row=simulate_episode(env,scen,horizon,ref,True,other,True)
                        row.update({'seed':seed,'reference_driver':direction,'dropout_fraction':fraction,
                                     'pre_sha256':sha(pre),'post_sha256':sha(post)})
                        rows.append(row);group.append(row)
                        write_csv(out/'05_fixed_history_episode_deltas.csv',rows)
                    steps=sum(x['steps'] for x in group)
                    summary={'seed':seed,'reference_driver':direction,'dropout_fraction':fraction,
                             'episodes':len(group),'steps':steps,
                             'reference_success_pct':100*statistics.mean(x['reference_success'] for x in group),
                             'reference_route_pct':statistics.mean(x['reference_route_pct'] for x in group),
                             'mean_abs_delta_steer_weighted':sum(x['mean_abs_delta_steer']*x['steps'] for x in group)/steps,
                             'mean_abs_delta_throttle_weighted':sum(x['mean_abs_delta_throttle']*x['steps'] for x in group)/steps,
                             'pct_steps_any_action_delta_gt0p25':100*sum(x['fraction_any_action_delta_gt0p25']*x['steps'] for x in group)/steps,
                             'pct_steps_steer_sign_flip':100*sum(x['fraction_steering_sign_flip_nontrivial']*x['steps'] for x in group)/steps,
                             'actor_hidden_l2_max':max(max(x['reference_actor_hidden_l2_max'],x['alt_actor_hidden_l2_max']) for x in group)}
                    summaries.append(summary)
                    write_csv(out/'06_fixed_history_summary.csv',summaries)
                    print('FIXED HISTORY',f'seed={seed:02}',direction,f'dropout={fraction:.0%}',
                          f'mean_abs_dsteer={summary["mean_abs_delta_steer_weighted"]:.4f}',
                          f'actions_diff>0.25={summary["pct_steps_any_action_delta_gt0p25"]:.1f}%',flush=True)
                finally:
                    env.close()
    write_json(out/'06_interpretation_rules.json',{
        'comparison':'Each checkpoint processes the SAME stored-on-the-fly observation history generated by reference policy; own actor memory and initial state, both deterministic.',
        'not_claim':'Alternative actions are NOT applied to simulator. No counterfactual reward/success can be attributed to them.',
        'hidden_state':'Only public predict() actor hidden/cell state evaluated, not internal critic memory or training-time gradient integrity.',
        'purpose':'Detect whether the last PPO update sharply alters the recurrent action function for actual encountered observation histories.',
        'validation_split':'1000..1049 only; does not inspect 2000..2099.'})
    return summaries


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--seeds',default='0,4,10,17')
    p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--mode',choices=['bc','drift'],required=True)
    a=p.parse_args()
    seeds=seeds_from_string(a.seeds);episode_seeds(a.episodes)
    if a.mode=='bc':run_action_controls(a.out,seeds,a.episodes)
    else:run_teacher_forcing(a.out,seeds,a.episodes)
if __name__=='__main__':main()
