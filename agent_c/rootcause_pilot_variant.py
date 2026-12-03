"""Start one *fresh* C optimizer pilot using the audited original training source.

This changes exactly ONE PPO kwarg in an in-memory copy of B_PPO_REFERENCE
before calling the original trainer. New run directory only; no resume.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

from agent_c import train_agent_c as original


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--variant',choices=['lr1e4','kl002'],required=True)
    parser.add_argument('--audit-output',required=True)
    args=parser.parse_args()
    overrides={'learning_rate':.0001} if args.variant=='lr1e4' else {'target_kl':.02}
    source=Path(original.__file__).resolve()
    txt=source.read_text(encoding='utf-8')
    required=('ppo = deepcopy(B_PPO_REFERENCE)', 'model = RecurrentPPO(',
              'model.learn(total_timesteps=args.steps', '"effective_ppo": ppo')
    if not all(needle in txt for needle in required):
        raise RuntimeError('Original training source changed since this package was reviewed; refusing to modify training semantics')
    rd=Path(original.RESULTS)/args.run
    if rd.exists():
        raise FileExistsError('Refusing to touch existing run: '+str(rd))
    expected_lr=original.B_PPO_REFERENCE.get('learning_rate')
    expected_kl=original.B_PPO_REFERENCE.get('target_kl')
    if expected_lr is None or abs(float(expected_lr) - .0003) > 1e-12 or expected_kl is not None:
        raise RuntimeError('Original PPO controls differ from audited lr=0.0003/target_kl=None; refusing one-variable comparison')
    # The original train_agent_c builds a *fresh* model; patched config is included
    # verbatim in run.json['effective_ppo']. It still snapshots original trainer.
    original.B_PPO_REFERENCE=deepcopy(original.B_PPO_REFERENCE)
    original.B_PPO_REFERENCE.update(overrides)
    intended={
       'kind':'one_variable_training_pilot','run':args.run,'seed':args.seed,
       'steps':args.steps,'n_steps':20480,'variant':args.variant,'overrides':overrides,
       'original_trainer_sha256':sha(source), 'wrapper_sha256':sha(__file__),
       'script_path':str(source),'created_utc':datetime.now(timezone.utc).isoformat(),
       'note':'Trainer invoked from original agent_c.train_agent_c.main with config overridden in memory; original runs unchanged.',
    }
    Path(args.audit_output).mkdir(parents=True,exist_ok=True)
    (Path(args.audit_output)/f'{args.variant}_intervention_before_training.json').write_text(
        json.dumps(intended,indent=2)+'\n',encoding='utf-8')
    print('PILOT VARIANT',json.dumps(intended),flush=True)
    save_argv=sys.argv
    try:
        sys.argv=[str(source),'--run',args.run,'--seed',str(args.seed),
                  '--steps',str(args.steps),'--n-steps','20480',
                  '--batch-size','256','--n-epochs','10','--milestone-steps','20480']
        original.main()
    finally:
        sys.argv=save_argv
        if rd.exists():
            # Keep wrapper provenance even for an interrupted/failed training run.
            (rd/'pilot_intervention.json').write_text(json.dumps(intended,indent=2)+'\n',encoding='utf-8')
            source_dir=rd/'source'
            if source_dir.is_dir():
                import shutil
                shutil.copy2(__file__,source_dir/'rootcause_pilot_variant.py')
    metadata_path=rd/'run.json'
    if not metadata_path.is_file():
        raise RuntimeError('Training run did not create run.json')
    md=json.loads(metadata_path.read_text(encoding='utf-8'))
    if md.get('status')!='complete' or md.get('actual_steps')!=args.steps:
        raise RuntimeError('Training not complete: '+str((md.get('status'),md.get('actual_steps'))))
    eff=md.get('effective_ppo',{})
    for key,value in overrides.items():
        if abs(float(eff.get(key,-999))-value)>1e-12:
            raise RuntimeError('Intervention not represented in original trainer metadata: '+key)
    print('PILOT VARIANT COMPLETE',args.run,flush=True)

if __name__=='__main__':
    main()
