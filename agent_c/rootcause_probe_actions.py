"""Instrumentation-only wrapper for existing Agent C validation evaluator.

Same loaded weights, actions, environment and dropout schedule. Observe policy actions
and LSTM-state norms with no intervention. Write one evidence JSON per invocation.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from sb3_contrib import RecurrentPPO
from agent_c import evaluate_agent_c as original


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str)+'\n',encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--episodes',type=int,default=10)
    parser.add_argument('--dropout-fraction',type=float,default=.30)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    if args.episodes < 1 or args.episodes > 50:
        parser.error('Only 1..50 validation episodes permitted')
    from agent_c.agent_c_config import RESULTS
    run_dir=Path(RESULTS)/args.run
    if not (run_dir/'run.json').is_file():
        raise FileNotFoundError(f'Frozen run missing {run_dir}')
    metrics={
      'steer':[],'throttle':[],'masked_steer':[],'unmasked_steer':[],
      'masked_throttle':[],'unmasked_throttle':[], 'hidden_l2':[],
      'nonfinite_hidden_count':0,'inference_steps':0,'episode_start_true':0,
    }
    pred_original=RecurrentPPO.predict

    def observed_predict(self, observation, *pos_args, **kw_args):
        action, nxt_state=pred_original(self,observation,*pos_args,**kw_args)
        a=np.asarray(action,dtype=np.float64).reshape(-1)
        o=np.asarray(observation,dtype=np.float64).reshape(-1)
        if a.shape!=(2,) or o.shape!=(275,) or not np.all(np.isfinite(a)):
            raise RuntimeError('Unexpected observation or action in instrumented original evaluator')
        sentinel=bool(np.isclose(o[1],.5,atol=1e-8,rtol=0) and np.isclose(o[2],.5,atol=1e-8,rtol=0))
        metrics['steer'].append(float(a[0]))
        metrics['throttle'].append(float(a[1]))
        metrics['masked_steer' if sentinel else 'unmasked_steer'].append(float(a[0]))
        metrics['masked_throttle' if sentinel else 'unmasked_throttle'].append(float(a[1]))
        metrics['inference_steps']+=1
        start=kw_args.get('episode_start',None)
        if start is None and len(pos_args)>=2:
            start=pos_args[1]
        if start is not None and bool(np.asarray(start).reshape(-1)[0]):
            metrics['episode_start_true']+=1
        # Recurrent LstmStates is a pair of actor/critic (hidden, cell) pairs.
        if nxt_state is not None:
            try:
                terms=[]
                for group in (nxt_state.pi, nxt_state.vf):
                    for tensor in group:
                        arr=np.asarray(tensor,dtype=np.float64)
                        if not np.all(np.isfinite(arr)):
                            metrics['nonfinite_hidden_count']+=1
                        terms.append(float(np.sum(arr*arr)))
                metrics['hidden_l2'].append(float(np.sqrt(sum(terms))))
            except (AttributeError, TypeError):
                # Missing/nonstandard state layout is preserved as a diagnostic warning.
                metrics['nonfinite_hidden_count']+=1
        return action,nxt_state

    RecurrentPPO.predict=observed_predict
    save_argv=sys.argv
    try:
        sys.argv=['agent_c.evaluate_agent_c','--run',args.run,'--checkpoint','final',
                  '--episodes',str(args.episodes),'--dropout-fraction',str(args.dropout_fraction),
                  '--dropout-seed-base','2000033']
        original.main()
    finally:
        RecurrentPPO.predict=pred_original
        sys.argv=save_argv
    # Search only evaluation folders for this exact checkpoint/episodes/condition/time.
    directories=sorted((run_dir/'evaluation_lane_state').iterdir(),key=lambda p:p.stat().st_mtime,reverse=True)
    found=[]
    for folder in directories:
        efile=folder/'evaluation.json'; sfile=folder/'summary.json'
        if not efile.is_file() or not sfile.is_file():
            continue
        e=json.loads(efile.read_text(encoding='utf-8'))
        if (e.get('status')=='complete' and Path(e.get('checkpoint','')).stem=='final' and
            e.get('scenario_seeds')==list(range(1000,1000+args.episodes)) and
            abs(float(e.get('lane_state_dropout',{}).get('target_decision_fraction',-1))-args.dropout_fraction)<1e-9):
            found.append(folder)
            break
    if len(found)!=1:
        raise RuntimeError('Unable to identify original evaluator output; retain raw console logs')
    folder=found[0]
    evaluation=json.loads((folder/'evaluation.json').read_text(encoding='utf-8'))
    summ=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    with (folder/'episodes.csv').open(encoding='utf-8',newline='') as fh:
        episodes=list(csv.DictReader(fh))
    actual_steps=sum(int(float(ep['policy_decisions'])) for ep in episodes)
    if metrics['inference_steps']!=actual_steps or len(episodes)!=args.episodes:
        raise RuntimeError('Probe action count differs from saved independent evaluation step count')
    def pct(values, fun):
        return 100*sum(bool(fun(x)) for x in values)/len(values) if values else None
    def avg(values):
        return statistics.mean(values) if values else None
    def std(values):
        return statistics.stdev(values) if len(values)>=2 else None
    output={
        'run':args.run,'dropout_pct':args.dropout_fraction*100,'episodes':args.episodes,
        'scenarios':f'1000-{999+args.episodes}',
        'checkpoint_sha256':evaluation.get('checkpoint_sha256'),
        'probe_source_sha256':sha(Path(__file__).resolve()),
        'eval_evidence_dir':str(folder),'success_pct':float(summ['success_rate'])*100,
        'route_pct':float(summ['mean_route_completion'])*100,
        'offroad_pct':float(summ['off_road_rate'])*100,
        'step_count':metrics['inference_steps'],
        'episode_starts':metrics['episode_start_true'],
        'steer_mean':avg(metrics['steer']), 'steer_std':std(metrics['steer']),
        'steer_abs_gt095_pct':pct(metrics['steer'],lambda x:abs(x)>.95),
        'steer_pos_gt095_pct':pct(metrics['steer'],lambda x:x>.95),
        'steer_neg_lt_minus095_pct':pct(metrics['steer'],lambda x:x<-.95),
        'throttle_mean':avg(metrics['throttle']), 'throttle_std':std(metrics['throttle']),
        'throttle_abs_gt095_pct':pct(metrics['throttle'],lambda x:abs(x)>.95),
        'throttle_pos_gt095_pct':pct(metrics['throttle'],lambda x:x>.95),
        'hidden_l2_mean':avg(metrics['hidden_l2']),
        'hidden_l2_max':max(metrics['hidden_l2']) if metrics['hidden_l2'] else None,
        'nonfinite_hidden_count':metrics['nonfinite_hidden_count'],
        'sentinel_proxy_step_count':len(metrics['masked_steer']),
        'steer_mean_during_sentinel':avg(metrics['masked_steer']),
        'steer_mean_outside_sentinel':avg(metrics['unmasked_steer']),
        'throttle_mean_during_sentinel':avg(metrics['masked_throttle']),
        'throttle_mean_outside_sentinel':avg(metrics['unmasked_throttle']),
        'observed_dropout_fraction_from_evaluator':summ.get('lane_state_dropout',{}).get('actual_masked_fraction'),
        'note':'Both observation values exactly 0.5 is a proxy, not an authoritative dropout event flag; natural values may coincide. Model actions not modified. 10-scene results exploratory.',
    }
    write_json(args.out,output)
    print('POLICY PROBE complete',args.out,flush=True)

if __name__=='__main__':
    main()
