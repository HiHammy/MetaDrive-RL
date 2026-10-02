import argparse, csv, hashlib, json, shutil
from datetime import datetime, timezone
from pathlib import Path
import gymnasium as gym
import numpy as np
from agent_b_config import ROOT, environment_config, run_path, versions, write_json, validate_spaces, episode, summarize

OBS_SIZE=275
CONDITIONS={"keep_1_2":[1,2],"keep_1_2_8":[1,2,8],"keep_0_1_2_8":[0,1,2,8]}
LABELS={0:"left_road_boundary_distance",1:"right_road_boundary_distance",2:"heading_error_to_reference_lane",8:"lateral_lane_position"}

class SelectedFeatureAblation(gym.Wrapper):
    def __init__(self, env, keep):
        super().__init__(env); self.keep=list(keep); self._raw=None; self._masked=None
    def _mask(self, obs):
        raw=np.asarray(obs).reshape(-1)
        if raw.shape!=(OBS_SIZE,): raise RuntimeError(f"Expected {OBS_SIZE}, got {raw.shape}")
        masked=np.zeros_like(raw)
        for i in self.keep: masked[i]=raw[i]
        return masked
    def reset(self, **kwargs):
        obs,info=self.env.reset(**kwargs); self._raw=np.asarray(obs).reshape(-1).copy(); self._masked=self._mask(self._raw); return self._masked,info
    def step(self, action):
        obs,r,t,tr,info=self.env.step(action); self._raw=np.asarray(obs).reshape(-1).copy(); self._masked=self._mask(self._raw); return self._masked,r,t,tr,info
    def audit_exactness(self):
        ok_keep=all(self._masked[i]==self._raw[i] for i in self.keep)
        tmp=self._masked.copy()
        for i in self.keep: tmp[i]=0.0
        return {"preserved_indices_exact":bool(ok_keep),"all_other_indices_zero":bool(np.all(tmp==0.0))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True); ap.add_argument('--condition',required=True,choices=sorted(CONDITIONS)); ap.add_argument('--checkpoint',default='final'); ap.add_argument('--episodes',type=int,default=5); ap.add_argument('--smoke-audit',action='store_true')
    args=ap.parse_args(); keep=CONDITIONS[args.condition]
    run=run_path(args.run); meta=json.loads((run/'run.json').read_text(encoding='utf-8'))
    if meta.get('status')!='complete': raise RuntimeError('Training run is not complete')
    vstart,vcount=meta['splits']['validation']
    if [vstart,vcount]!=[1000,50]: raise RuntimeError(f'Unexpected validation split: {[vstart,vcount]}')
    checkpoint=run/'checkpoints'/f'{args.checkpoint}.zip'
    current=versions()
    from agent_b_env import AgentBMetaDriveEnv
    from stable_baselines3 import PPO
    config=environment_config('validation',base=meta['env_overrides'],splits=meta['splits'])
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=run/'evaluation'/f'{args.checkpoint}_minimal_{args.condition}_{stamp}'; out.mkdir(parents=True,exist_ok=False)
    record={"run":args.run,"condition":args.condition,"keep_indices":keep,"keep_labels":[LABELS[i] for i in keep],"checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"split":"validation","scenario_seeds":list(range(vstart,vstart+args.episodes)),"deterministic_policy":True,"device":"cpu","all_other_observation_values_zero":True,"versions":current,"env_config":config,"status":"started"}
    write_json(out/'evaluation.json',record)
    env=SelectedFeatureAblation(AgentBMetaDriveEnv(config),keep); rows=[]; audits=0
    try:
        validate_spaces(env); model=PPO.load(str(checkpoint),device='cpu')
        def predict(obs):
            nonlocal audits
            if args.smoke_audit:
                a=env.audit_exactness()
                if not all(a.values()): raise RuntimeError(f'Mask semantics failed: {a}')
                audits+=1
            return model.predict(obs,deterministic=True)[0]
        with (out/'episodes.csv').open('w',newline='',encoding='utf-8') as h:
            w=None
            for seed in range(vstart,vstart+args.episodes):
                row=episode(env,predict,seed,config['horizon'])
                if w is None: w=csv.DictWriter(h,fieldnames=list(row)); w.writeheader()
                w.writerow(row); h.flush(); rows.append(row)
                print(f"Seed {seed}: success={row['success']} collision={row['any_collision']} offroad={row['out_of_road']} route={row['route_completion']:.1%} reward={row['episode_reward']:.2f}",flush=True)
    finally: env.close()
    s=summarize(rows); s['condition']=args.condition; s['keep_indices']=keep; s['keep_labels']=[LABELS[i] for i in keep]
    if args.smoke_audit: s['smoke_audit']={"policy_inputs_checked":audits,"mask_semantics_passed":True}
    write_json(out/'summary.json',s); record['status']='complete'; record['summary']=s; write_json(out/'evaluation.json',record)
    print('\n'+json.dumps(s,indent=2)); print(f'Validation saved: {out}')
if __name__=='__main__': main()
