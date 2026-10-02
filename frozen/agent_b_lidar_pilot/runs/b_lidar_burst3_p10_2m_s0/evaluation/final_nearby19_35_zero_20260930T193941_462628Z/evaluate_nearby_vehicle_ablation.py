"""Evaluate frozen Agent B checkpoints with ONLY nearby-vehicle features removed.

Mask: 19:35 = 0.0
Preserved: 0:19 ego/navigation, 35:275 raw LiDAR.
Validation-only; no training or checkpoint changes.
"""
import argparse, csv, hashlib, json, shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import gymnasium as gym
from agent_b_config import ROOT, environment_config, run_path, versions, write_json, validate_spaces, episode, summarize

OBS_SIZE=275; NEARBY_START=19; NEARBY_END=35; LIDAR_START=35; LIDAR_END=275

class NearbyVehicleAblation(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_raw=None; self.last_masked=None
    def _mask(self, obs):
        raw=np.asarray(obs).reshape(-1)
        if raw.shape!=(OBS_SIZE,): raise RuntimeError(f'Expected 275 obs values, got {raw.shape}')
        masked=raw.copy(); masked[NEARBY_START:NEARBY_END]=0.0
        self.last_raw=raw.copy(); self.last_masked=masked.copy()
        return masked
    def reset(self, **kwargs):
        obs,info=self.env.reset(**kwargs); return self._mask(obs),info
    def step(self, action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        return self._mask(obs),reward,terminated,truncated,info
    def audit(self):
        raw=self.last_raw; masked=self.last_masked
        return {
            'ego_nav_0_19_exact': bool(np.array_equal(raw[:19], masked[:19])),
            'nearby_19_35_all_zero': bool(np.all(masked[19:35]==0.0)),
            'lidar_35_275_exact': bool(np.array_equal(raw[35:275], masked[35:275])),
        }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True); p.add_argument('--checkpoint',default='final')
    p.add_argument('--episodes',type=int,default=5); p.add_argument('--smoke-audit',action='store_true')
    a=p.parse_args()
    run=run_path(a.run); meta_path=run/'run.json'
    if not meta_path.is_file(): p.error(f'Missing {meta_path}')
    meta=json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('status')!='complete': p.error('Run is not complete')
    start,count=meta['splits']['validation']
    if not 1<=a.episodes<=count: p.error(f'episodes must be 1..{count}')
    ckpt=run/'checkpoints'/f'{a.checkpoint}.zip'
    if not ckpt.is_file(): p.error(f'Missing checkpoint {ckpt}')
    cur=versions()
    for package,saved in meta['versions']['packages'].items():
        if cur['packages'][package].split('+')[0]!=saved.split('+')[0]:
            raise RuntimeError(f'{package} version mismatch')
    from agent_b_env import AgentBMetaDriveEnv
    from stable_baselines3 import PPO
    config=environment_config('validation',base=meta['env_overrides'],splits=meta['splits'])
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=run/'evaluation'/f'{a.checkpoint}_nearby19_35_zero_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(Path(__file__).resolve(),out/Path(__file__).name)
    for n in ('agent_b_config.py','agent_b_env.py'): shutil.copy2(ROOT/n,out/n)
    record={'run':a.run,'checkpoint':str(ckpt),'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            'split':'validation','scenario_seeds':list(range(start,start+a.episodes)),'deterministic_policy':True,
            'device':'cpu','versions':cur,'env_config':config,
            'observation_ablation':{'type':'nearby_vehicle_block_zero','masked_python_slice':'19:35','mask_value':0.0,
                                    'preserved_ego_nav_slice':'0:19','preserved_raw_lidar_slice':'35:275'},'status':'started'}
    write_json(out/'evaluation.json',record)
    env=NearbyVehicleAblation(AgentBMetaDriveEnv(config)); rows=[]; audits=[]
    try:
        validate_spaces(env); model=PPO.load(str(ckpt),device='cpu')
        def predict(obs):
            if a.smoke_audit:
                ad=env.audit()
                if not all(ad.values()): raise RuntimeError(f'Mask audit failed: {ad}')
                audits.append(ad)
            return model.predict(obs,deterministic=True)[0]
        with (out/'episodes.csv').open('w',newline='',encoding='utf-8') as h:
            writer=None
            for seed in range(start,start+a.episodes):
                row=episode(env,predict,seed,config['horizon'])
                if writer is None:
                    writer=csv.DictWriter(h,fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); h.flush(); rows.append(row)
                print(f"Seed {seed}: success={row['success']} collision={row['any_collision']} offroad={row['out_of_road']} route={row['route_completion']:.1%} reward={row['episode_reward']:.2f}",flush=True)
    finally: env.close()
    summary=summarize(rows); summary['observation_ablation']=record['observation_ablation']
    if a.smoke_audit:
        summary['smoke_audit']={'policy_inputs_checked':len(audits),'all_ego_nav_0_19_exact':all(x['ego_nav_0_19_exact'] for x in audits),
                                'all_nearby_19_35_zero':all(x['nearby_19_35_all_zero'] for x in audits),
                                'all_lidar_35_275_exact':all(x['lidar_35_275_exact'] for x in audits)}
    write_json(out/'summary.json',summary); record['status']='complete'; record['summary']=summary; write_json(out/'evaluation.json',record)
    print('\n'+json.dumps(summary,indent=2)); print(f'Validation saved: {out}')
if __name__=='__main__': main()
