r"""Counterfactual LiDAR ablation on frozen MetaDrive Agent A/B clean trajectories.

Run from the project root:
    .\.venv\Scripts\python.exe -m agent_b.agent_b_lidar_ablation_sensitivity

Requires the earlier, validated `agent_b_gaussian_action_sensitivity.py`
file in agent_b/.  No noisy/ablated policy actions are executed. All executed
trajectories are the exact baseline 30%-paired-lane-dropout trajectories and
must reproduce their archived per-episode results.

Two genuinely distinct interventions:
  no_return: replace ALL 240 normalized LiDAR beams with 1.0 (no obstacle hits)
  all_near:  replace ALL beams with 0.0 (artificial maximum-proximity hits)

Neither is a naturalistic model of a physical LiDAR disconnect. They test
policy dependence and out-of-distribution input behavior. Nothing is trained.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from stable_baselines3 import PPO

from agent_b.agent_b_config import EVENTS
from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_b.agent_b_gaussian_action_sensitivity import (
    ROOT, SCENARIOS, LANE_FRACTION, LANE_SEED_BASE,
    A_RUN, B_RUN, A_REF_PATTERN, B_REF_PATTERN,
    load_frozen_module, load_reference, compare_baseline, sha256, action_vector,
)

INTERVENTIONS = {'no_return_all_1': 1.0, 'all_near_all_0': 0.0}
FIELDS = (
    'agent','training_seed','scenario_seed','decision_index','intervention',
    'lane_state_masked','valid_lidar_returns',
    'clean_steer','clean_longitudinal','ablated_steer','ablated_longitudinal',
    'abs_steer_delta','abs_longitudinal_delta','action_l2_delta',
)


def run_trajectory(agent, model, lane, seed, horizon, writer):
    lane.rng_seed = LANE_SEED_BASE + seed
    lane.rng = np.random.default_rng(lane.rng_seed)
    before = lane.masked_decisions
    obs, _ = lane.reset(seed=seed)
    masked_this_obs = lane.masked_decisions - before
    assert masked_this_obs in (0,1)

    accumulated_reward = 0.0
    masked_total = 0
    flags = {event: False for event in EVENTS}
    for decision in range(1, horizon+1):
        obs = np.asarray(obs)
        if obs.shape != (275,) or not np.all(np.isfinite(obs)):
            raise RuntimeError(f'Unexpected observation {agent}/{seed}/{decision}')
        clean_action = action_vector(model, obs)
        n_valid = int(np.count_nonzero(obs[35:275] < 1.0))
        masked_total += masked_this_obs

        for name, fill_value in INTERVENTIONS.items():
            ablated = np.array(obs, copy=True)
            ablated[35:275] = fill_value
            if not np.array_equal(ablated[:35], obs[:35]):
                raise AssertionError('Non-LiDAR observation unexpectedly modified')
            if not np.all(ablated[35:275] == fill_value):
                raise AssertionError('LiDAR intervention failed')
            action = action_vector(model, ablated)
            delta = np.abs(action - clean_action)
            writer.writerow({
                'agent': agent, 'training_seed':0, 'scenario_seed':seed,
                'decision_index':decision, 'intervention':name,
                'lane_state_masked':int(masked_this_obs),
                'valid_lidar_returns':n_valid,
                'clean_steer':float(clean_action[0]),
                'clean_longitudinal':float(clean_action[1]),
                'ablated_steer':float(action[0]),
                'ablated_longitudinal':float(action[1]),
                'abs_steer_delta':float(delta[0]),
                'abs_longitudinal_delta':float(delta[1]),
                'action_l2_delta':float(np.linalg.norm(delta)),
            })

        previous = lane.masked_decisions
        obs, reward, terminated, truncated, info = lane.step(clean_action)
        accumulated_reward += float(reward)
        for event in EVENTS:
            flags[event] |= bool(info.get(event, False))
        if terminated or truncated:
            if 'route_completion' not in info:
                raise RuntimeError(f'Missing route_completion on {agent}/{seed}')
            return {
                'agent':agent, 'scenario_seed':seed,
                'success':bool(info.get('arrive_dest', False)),
                'crash_vehicle':flags['crash_vehicle'],
                'out_of_road':flags['out_of_road'],
                'route_completion':float(info['route_completion']),
                'episode_reward':accumulated_reward,
                'episode_length':decision,
                'masked_decisions':masked_total,
            }
        masked_this_obs = lane.masked_decisions - previous
        assert masked_this_obs in (0,1)
    raise RuntimeError(f'Episode did not terminate: {agent}/{seed}')


def summarize(csv_path: Path):
    print('\n=== SAME-OBSERVATION POLICY RESPONSE TO COMPLETE LiDAR REPLACEMENT ===')
    print('No-return (1.0) and all-near (0.0) are separate OOD interventions.')
    print('Only ORIGINAL clean actions were executed; these are NOT success rates.')
    with csv_path.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    for agent in ('A','B'):
        for name in INTERVENTIONS:
            group = [r for r in rows if r['agent']==agent and r['intervention']==name]
            if len(group)==0:
                raise RuntimeError(f'Missing rows {agent}/{name}')
            steer = np.array([float(r['abs_steer_delta']) for r in group])
            lon = np.array([float(r['abs_longitudinal_delta']) for r in group])
            masked = np.array([int(r['lane_state_masked'])==1 for r in group])
            valid = np.array([int(r['valid_lidar_returns'])>0 for r in group])
            changed = np.maximum(steer,lon) > 0.05
            print(f'{agent} {name}: n={len(group)}, '
                  f'mean_abs_steer={steer.mean():.5f}, '
                  f'p95_abs_steer={np.percentile(steer,95):.5f}, '
                  f'mean_abs_longitudinal={lon.mean():.5f}, '
                  f'fraction_any_delta_gt_0.05={changed.mean():.1%}, '
                  f'scans_with_returns={valid.mean():.1%}')
            for label, subset in [('lane_masked',masked),('lane_unmasked',~masked)]:
                if np.any(subset):
                    print(f'    {label}: n={subset.sum()} '
                          f'mean_abs_steer={steer[subset].mean():.5f} '
                          f'fraction_any_delta_gt_0.05={changed[subset].mean():.1%}')
            scenario_averages = [np.mean([float(r['abs_steer_delta']) for r in group
                                         if int(r['scenario_seed'])==s]) for s in SCENARIOS]
            print(f'    unweighted_mean_of_10_scenario_steer_means={np.mean(scenario_averages):.5f}')


def main():
    for name in ('agent_b_config.py','agent_b_env.py','lane_state_dropout.py'):
        active = ROOT / 'agent_b' / name
        frozen = ROOT / 'frozen/agent_b_lane12_v1/active_refined_source' / name
        if active.read_bytes()!=frozen.read_bytes():
            raise RuntimeError(f'Frozen/source parity error: {name}')
    a_meta=json.loads((A_RUN/'run.json').read_text(encoding='utf-8'))
    b_meta=json.loads((B_RUN/'run.json').read_text(encoding='utf-8'))
    if a_meta['splits']['validation']!=[1000,50] or b_meta['splits']['validation']!=[1000,50]:
        raise RuntimeError('Unexpected frozen validation splits')
    if any(s<1000 or s>1049 for s in SCENARIOS):
        raise RuntimeError('Only validation scenarios are permitted')

    a_cfg_module=load_frozen_module(
        A_RUN/'source/agent_a_config.py', 'frozen_a_cfg_lidar_ablation')
    a_env_module=load_frozen_module(
        A_RUN/'source/agent_a_env.py', 'frozen_a_env_lidar_ablation')
    a_cfg=a_cfg_module.environment_config(
        'validation',base=a_meta['env_overrides'],splits=a_meta['splits'])
    b_cfg=dict(b_meta['env_overrides'])
    b_cfg.update(start_seed=1000,num_scenarios=50)
    if a_cfg!=b_cfg:
        raise RuntimeError('Agent A and B environment configurations differ')

    a_ref,a_ref_file=load_reference(ROOT/'results/agent_b/lane_state_a_eval',A_REF_PATTERN)
    b_ref,b_ref_file=load_reference(
        ROOT/'results/agent_b/b_lane12_burst3_p30_2m_s0/evaluation_lane_state',
        B_REF_PATTERN)
    agents=(('A',A_RUN/'final.zip',a_env_module.AgentAMetaDriveEnv,a_cfg,a_ref),
            ('B',B_RUN/'final.zip',AgentBMetaDriveEnv,b_cfg,b_ref))
    for _,model_file,_,_,_ in agents:
        if not model_file.is_file():
            raise FileNotFoundError(model_file)

    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output_dir=ROOT/'results/agent_b/lidar_ablation_sensitivity'/f'frozen_A_B_s0_10scenarios_{stamp}'
    output_dir.mkdir(parents=True,exist_ok=False)
    for name in ('agent_b_lidar_ablation_sensitivity.py',
                 'agent_b_gaussian_action_sensitivity.py',
                 'lane_state_dropout.py'):
        shutil.copy2(ROOT/'agent_b'/name,output_dir/name)
    protocol={
        'status':'started',
        'purpose':'counterfactual instantaneous policy sensitivity to two constant-LiDAR interventions',
        'NOT_outcome_evaluation':True,
        'executed_policy':'frozen deterministic PPO on clean LiDAR with paired lane-state dropout',
        'interventions':INTERVENTIONS,
        'interpretation_warning':'all-near 0 is not a realistic sensor disconnect; no-return 1 suppresses obstacle detections',
        'scenario_seeds':list(SCENARIOS), 'training_seed':0,
        'lane_mask_indices':[1,2],'lane_mask_value':0.5,
        'lane_dropout_fraction':LANE_FRACTION,'lane_burst_length':3,
        'lane_seed_rule':'2000033 + scenario_seed',
        'model_sha256':{a:sha256(p) for a,p,*_ in agents},
        'source_references':{'A':str(a_ref_file),'B':str(b_ref_file)},
        'same_frozen_environment_config':True,
        'reserved_test_scenarios_used':False,
    }
    protocol_path=output_dir/'protocol.json'
    protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('Results folder:',output_dir,flush=True)
    episodes=[]
    path=output_dir/'paired_actions.csv'
    try:
        with path.open('w',newline='',encoding='utf-8') as fh:
            writer=csv.DictWriter(fh,fieldnames=FIELDS)
            writer.writeheader()
            for agent,model_file,env_type,cfg,ref in agents:
                model=PPO.load(str(model_file),device='cpu')
                lane=LaneStateBurstDropout(env_type(cfg),target_fraction=LANE_FRACTION,
                                          burst_length=3,rng_seed=LANE_SEED_BASE,
                                          mask_value=0.5)
                try:
                    for seed in SCENARIOS:
                        result=run_trajectory(agent,model,lane,seed,cfg['horizon'],writer)
                        compare_baseline(result,ref[seed],agent)
                        episodes.append(result)
                        fh.flush()
                        print(f'PASS baseline {agent} scenario {seed}: '
                              f'steps={result["episode_length"]} '
                              f'success={result["success"]} '
                              f'route={result["route_completion"]:.2%}',flush=True)
                finally:
                    lane.close()
        with (output_dir/'clean_episodes.csv').open('w',newline='',encoding='utf-8') as fh:
            writer=csv.DictWriter(fh,fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
        summarize(path)
        protocol.update(status='complete',clean_episodes_completed=len(episodes),
                        paired_action_observations=sum(r['episode_length'] for r in episodes)*len(INTERVENTIONS),
                        files=['paired_actions.csv','clean_episodes.csv','protocol.json'])
        protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        print('\nLiDAR ABLATION SENSITIVITY DIAGNOSTIC COMPLETE',flush=True)
        print('Upload:',path,flush=True)
        print('Upload:',protocol_path,flush=True)
    except BaseException:
        print('INCOMPLETE: partial output saved at',output_dir,flush=True)
        raise

if __name__=='__main__':
    main()
