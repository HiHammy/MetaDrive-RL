"""Fresh SAC training and locked deterministic validation on MetaDrive."""
from __future__ import annotations
from copy import deepcopy
import csv
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from .protocol import (ROOT, EVENTS, MASK_VALUE, BURST_LENGTH, DROP_FRACTION,
                       DROP_TRAIN_SEED_BASE, DROP_EVAL_SEED_BASE,
                       VALIDATION_SCENARIOS, new_run, now, sha, write_json,
                       protocol_check, checked_existing_run)

SAC_DEFAULTS = {
    'learning_rate': 3e-4,
    'buffer_size': 100_000,
    'learning_starts': 5_000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 'auto',
    'target_update_interval': 1,
    'policy_kwargs': {'net_arch': [256,256]},
}


class ScenarioSamplingEnv:  # factory object; subclass created at runtime after checking source
    @staticmethod
    def make(seed, cfg):
        from agent_b.agent_b_env import AgentBMetaDriveEnv
        class SeededMetaDrive(AgentBMetaDriveEnv):
            # Matches the scenario-sampler behavior in the frozen Agent B trainer.
            def __init__(self, config):
                self._training_scenario_rng = np.random.RandomState(seed)
                super().__init__(config)
            def reset(self, seed=None, options=None):
                if options:
                    raise RuntimeError('Unexpected nonempty environment reset options')
                if seed is None:
                    seed = int(self._training_scenario_rng.randint(
                        self.start_index, self.start_index+self.num_scenarios))
                return super().reset(seed=seed)
        return SeededMetaDrive(cfg)


def train(seed, steps, kind='pilot', device='cpu', eval_episodes=50):
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    from agent_c.agent_c_config import environment_config
    from agent_b.lane_state_dropout import LaneStateBurstDropout

    plan = protocol_check(check_environment=True)
    cfg = deepcopy(environment_config('train'))
    if cfg['start_seed'] != 0 or cfg['num_scenarios'] != 500:
        raise RuntimeError('Training scenario split changed')
    run = new_run(seed,steps,kind)
    (run/'checkpoints').mkdir()
    (run/'logs').mkdir()
    hyper=deepcopy(SAC_DEFAULTS)
    if kind=='smoke':
        hyper['learning_starts']=256
        hyper['buffer_size']=5_000
    if device not in ('cpu','cuda'):
        raise ValueError('Device must be cpu or cuda')
    data={'kind':'agent_d_sac_lane12_v1','status':'created',
          'training_seed':seed,'requested_steps':steps,
          'algorithm':'SAC','policy':'MlpPolicy',
          'network_note':'2x256 SAC MLP (different architecture and parameter count than PPO B)',
          'device':device,'hyperparameters':hyper,'protocol':plan,
          'created_utc':now(),
          'training_scenario_sampler':'numpy RandomState(seed), uniform 0..499, reset(seed=None) after first episode',
          'training':'fresh initialization; no old PPO or SAC weights',
          'checkpoint_resume':'model snapshots are for inference; replay buffer and RNG not saved; do not resume training from them'}
    write_json(run/'run.json',data)
    env = None
    begin=time.monotonic()
    print('SAC RUN:',run,flush=True)
    print(f'START seed={seed} steps={steps} device={device} train dropout={DROP_FRACTION:.0%}',flush=True)
    try:
        base=ScenarioSamplingEnv.make(seed,cfg)
        masked=LaneStateBurstDropout(base,target_fraction=DROP_FRACTION,
                                    burst_length=BURST_LENGTH,
                                    rng_seed=DROP_TRAIN_SEED_BASE+seed,
                                    mask_value=MASK_VALUE)
        env=Monitor(masked,filename=str(run/'logs'/'train'))
        if tuple(env.observation_space.shape)!=(275,) or tuple(env.action_space.shape)!=(2,):
            raise RuntimeError('Unexpected policy interface')
        model=SAC('MlpPolicy',env,seed=seed,device=device,verbose=0,**hyper)
        model.set_logger(configure(str(run/'logs'), ['csv']))
        params=sum(p.numel() for p in model.policy.parameters())
        data['policy_parameter_count']=int(params)
        data['status']='training'
        write_json(run/'run.json',data)

        class StatusCallback(BaseCallback):
            def __init__(self):
                super().__init__(verbose=0)
                self.episode_rewards=[]
            def _on_step(self):
                t=int(self.num_timesteps)
                for info in self.locals.get('infos',[]):
                    ep=info.get('episode') if isinstance(info,dict) else None
                    if ep is not None:
                        self.episode_rewards.append(float(ep['r']))
                        self.episode_rewards=self.episode_rewards[-100:]
                if t%10_000==0 or t==steps:
                    elapsed=(time.monotonic()-begin)/60
                    recent=np.mean(self.episode_rewards) if self.episode_rewards else float('nan')
                    print(f'PROGRESS {t:,}/{steps:,} env steps | elapsed {elapsed:.1f} min | '
                          f'last100 training reward {recent:.2f}',flush=True)
                interval=25_000 if kind!='smoke' else steps
                if t%interval==0 or t==steps:
                    dest=run/'checkpoints'/f'agent_d_{t}_steps.zip'
                    self.model.save(str(dest))
                    print('CHECKPOINT:',dest.name,flush=True)
                return True

        model.learn(total_timesteps=steps,callback=StatusCallback(),log_interval=10)
        if int(model.num_timesteps)!=steps:
            raise RuntimeError(f'Training steps mismatch {model.num_timesteps} vs {steps}')
        path=run/'checkpoints'/'final.zip'
        model.save(str(path))
        data['status']='trained'
        data['actual_steps']=int(model.num_timesteps)
        data['train_wall_seconds']=round(time.monotonic()-begin,2)
        data['final_checkpoint_sha256']=sha(path)
        data['train_dropout_statistics']=masked.statistics()
        write_json(run/'run.json',data)
        print('TRAINING COMPLETE. Starting deterministic validation...',flush=True)
    except BaseException:
        data['status']='failed_or_interrupted'
        data['error']=traceback.format_exc()
        write_json(run/'run.json',data)
        raise
    finally:
        if env is not None:env.close()
    # Release the SAC replay buffer before starting evaluation (RAM can be substantial).
    del model
    # Validation is separate and must NOT affect training or reference model.
    evaluation(run.name,episodes=eval_episodes)
    return run


def _evaluate_condition(model,training_seed,config,dropout,scenarios,output):
    from agent_b.agent_b_env import AgentBMetaDriveEnv
    from agent_b.lane_state_dropout import LaneStateBurstDropout
    env=LaneStateBurstDropout(AgentBMetaDriveEnv(config),
                              target_fraction=dropout,burst_length=BURST_LENGTH,
                              rng_seed=DROP_EVAL_SEED_BASE,mask_value=MASK_VALUE)
    rows=[]
    try:
        for i,scenario in enumerate(scenarios,1):
            # Matches the per-scenario independent dropout RNG of Agent B/C evaluators.
            env.rng=np.random.default_rng(DROP_EVAL_SEED_BASE+scenario)
            env.rng_seed=DROP_EVAL_SEED_BASE+scenario
            obs,_=env.reset(seed=scenario)
            if tuple(np.asarray(obs).shape)!=(275,):
                raise RuntimeError('Unexpected validation observation shape')
            episode_reward=0.0
            flags={event:False for event in EVENTS}
            for t in range(1,int(config['horizon'])+1):
                action,_=model.predict(obs,deterministic=True)
                a=np.asarray(action,dtype=np.float64).reshape(-1)
                if a.shape!=(2,) or not np.isfinite(a).all():
                    raise RuntimeError(f'Invalid SAC action scenario {scenario} at t {t}')
                obs,reward,terminated,truncated,info=env.step(a)
                episode_reward+=float(reward)
                for k in EVENTS:
                    flags[k]=flags[k] or bool(info.get(k,False))
                if terminated or truncated:
                    if 'route_completion' not in info:
                        raise RuntimeError('Missing terminal route_completion')
                    route=float(info['route_completion'])
                    if not math.isfinite(route) or not 0<=route<=1.01:
                        raise RuntimeError('Invalid route completion '+str(route))
                    rows.append(dict(training_seed=training_seed,
                                     scenario_seed=scenario,dropout_fraction=dropout,
                                     success=int(bool(info.get('arrive_dest',False))),
                                     route_completion=route,offroad=int(flags['out_of_road']),
                                     crash_vehicle=int(flags['crash_vehicle']),
                                     any_collision=int(any(flags[k] for k in EVENTS if k.startswith('crash_'))),
                                     reward=episode_reward,steps=t,
                                     terminated=int(bool(terminated)),truncated=int(bool(truncated))))
                    break
            else:
                raise RuntimeError('Validation episode exceeded frozen horizon')
            if i==1 or i%10==0 or i==len(scenarios):
                print(f'  EVAL dropout={dropout:.0%} {i}/{len(scenarios)} scenarios',flush=True)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            w.writeheader();w.writerows(rows)
        return {'episodes':len(rows),'success_pct':round(100*np.mean([r['success'] for r in rows]),3),
                'route_pct':round(100*np.mean([r['route_completion'] for r in rows]),3),
                'offroad_pct':round(100*np.mean([r['offroad'] for r in rows]),3),
                'collision_pct':round(100*np.mean([r['any_collision'] for r in rows]),3),
                'mean_reward':round(float(np.mean([r['reward'] for r in rows])),3),
                'episode_csv':str(output.name)}
    finally:
        env.close()


def evaluation(run_name,episodes=50):
    from stable_baselines3 import SAC
    from agent_c.agent_c_config import environment_config
    plan=protocol_check(check_environment=True)
    run,meta=checked_existing_run(run_name)
    if meta['protocol']['env_config']!=plan['env_config'] or meta['protocol']['splits']!=plan['splits']:
        raise RuntimeError('Training environment drift since this SAC run')
    if not 1<=episodes<=50:raise ValueError('Validation episodes must be 1..50')
    out=run/'evaluation'
    out.mkdir(exist_ok=True)
    signature=f'n{episodes}'
    summary_path=out/f'summary_{signature}.json'
    if summary_path.exists():
        raise FileExistsError(f'Existing evaluation preserved; refusing overwrite: {summary_path}')
    model=SAC.load(str(run/'checkpoints'/'final.zip'),device='cpu')
    if tuple(model.observation_space.shape)!=(275,) or tuple(model.action_space.shape)!=(2,):
        raise RuntimeError('Checkpoint policy shape mismatch')
    scenarios=VALIDATION_SCENARIOS[:episodes]
    cfg=deepcopy(environment_config('validation'))
    result={'suite':'agent_d_sac_pilot','run':run.name,'episodes_per_condition':episodes,
            'scenario_seeds':list(scenarios),
            'checkpoint_sha256':sha(run/'checkpoints'/'final.zip'),
            'evaluation_policy':'deterministic SAC, no policy memory',
            'eval_rng_base':DROP_EVAL_SEED_BASE,'conditions':{},'created_utc':now()}
    for fraction,key in ((0.0,'clean'),(0.30,'dropout30')):
        dest=out/f'{key}_episodes_{signature}.csv'
        if dest.exists():
            raise FileExistsError('Existing evaluation detail; refusing overwrite: '+str(dest))
        result['conditions'][key]=_evaluate_condition(model,int(meta['training_seed']),cfg,fraction,scenarios,dest)
    write_json(summary_path,result)
    meta['status']='complete'
    meta.setdefault('evaluations',[]).append(str(summary_path.relative_to(run)))
    write_json(run/'run.json',meta)
    print('EVALUATION COMPLETE:',json.dumps(result['conditions'],indent=2),flush=True)
    print('RESULTS:',run,flush=True)
    return run
