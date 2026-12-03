"""CLI for isolated Agent D / Soft Actor-Critic experiment."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .protocol import ROOT, protocol_check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['preflight','smoke','pilot','evaluate'],required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=100_000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--run',default='')
    p.add_argument('--episodes',type=int,default=50)
    a=p.parse_args()
    if Path.cwd().resolve()!=ROOT.resolve():
        raise RuntimeError('Launch from original MetaDriveRL project root')
    if not 0<=a.seed<=19:
        p.error('Training seed must be in 0..19')
    if not 1<=a.episodes<=50:
        p.error('Episodes must be 1..50 (VALIDATION ONLY)')
    if a.mode in ('preflight','pilot','smoke'):
        plan=protocol_check(check_environment=True)
        if a.mode=='preflight':
            info={'status':'pass','algorithm':'SAC (feedforward MlpPolicy)',
                  'versions':plan['versions'],'source_hashes_verified':True,
                  'environment':'frozen Agent B/C task',
                  'training_scenarios':'0..499','validation':'1000..1049',
                  'reserved_test':'2000..2099 UNTOUCHED',
                  'observation_dim':275,'action_dim':2,
                  'dropout':'paired indices [1,2] = 0.5 in three-decision bursts, 30% train',
                  'training_triggered':False}
            print('PREFLIGHT PASS:',json.dumps(info,indent=2),flush=True)
            return
        if a.mode=='smoke':
            steps=2_048
            episodes=2
        else:
            if not 5_000<=a.steps<=2_007_040:
                p.error('Pilot steps must be 5000..2007040')
            steps=a.steps
            episodes=a.episodes
        if a.run:
            p.error('--run applies only to evaluate mode')
        from .engine import train
        train(seed=a.seed,steps=steps,kind=a.mode,device=a.device,eval_episodes=episodes)
        return
    if not a.run:
        p.error('Evaluate mode requires --run NAME of an existing Agent D run')
    from .engine import evaluation
    evaluation(a.run,episodes=a.episodes)

if __name__=='__main__':main()
