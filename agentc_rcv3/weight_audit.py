"""Tests A+B: read-only late-update weight changes and recorded validation outcomes.

Loads *only* policy.pth as weights_only=True; never unpickles arbitrary model metadata.
Compares the final post-optimizer policy against the pre-final checkpoint, and
its norm against four preceding update magnitudes per seed.
"""
from __future__ import annotations
import argparse
import csv
import io
import math
from pathlib import Path
import statistics
import zipfile

from .common import (C_RESULTS,PRIOR_STEPS,ensure_run,seeds_from_string,
                     read_json,write_csv,write_json,sha,mean_or_none)


def load_policy_weights(path):
    import torch
    with zipfile.ZipFile(path) as z:
        matches=[i for i in z.namelist() if i=='policy.pth']
        if len(matches)!=1:raise RuntimeError(f'Expected one policy.pth in {path}')
        state=torch.load(io.BytesIO(z.read(matches[0])),map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or not state:raise RuntimeError('policy.pth was not a nonempty state dict')
    for k,v in state.items():
        if not isinstance(v,torch.Tensor):raise RuntimeError(f'Unsupported non-tensor policy member {k}')
        if not torch.isfinite(v.double()).all().item():raise RuntimeError(f'Nonfinite weight in {path}: {k}')
    return state


def group(name):
    if 'lstm_actor' in name:return 'actor_lstm'
    if 'lstm_critic' in name:return 'critic_lstm'
    if 'action_net' in name:return 'action_head'
    if 'value_net' in name:return 'value_head'
    if name.endswith('log_std') or '.log_std' in name:return 'log_std'
    if 'mlp_extractor' in name:return 'shared_mlp'
    if 'features_extractor' in name:return 'features'
    return 'other'


def compare_weights(a,b):
    if a.keys()!=b.keys():raise RuntimeError('Policy parameter key mismatch; no trustworthy comparison')
    stats={}
    for key in a:
        x=a[key].detach().double().reshape(-1)
        y=b[key].detach().double().reshape(-1)
        if x.shape!=y.shape:raise RuntimeError(f'Policy tensor shape changed: {key}')
        g=group(key)
        rec=stats.setdefault(g,{'before2':0.,'delta2':0.,'n':0,'max_abs':0.})
        dif=y-x
        rec['before2']+=float((x*x).sum().item())
        rec['delta2']+=float((dif*dif).sum().item())
        rec['n']+=x.numel()
        if dif.numel():rec['max_abs']=max(rec['max_abs'],float(dif.abs().max().item()))
    stats['total']={'before2':sum(v['before2'] for v in stats.values()),
                    'delta2':sum(v['delta2'] for v in stats.values()),
                    'n':sum(v['n'] for v in stats.values()),
                    'max_abs':max(v['max_abs'] for v in stats.values())}
    return {g:{'delta_l2':math.sqrt(v['delta2']),
               'relative_change':math.sqrt(v['delta2'])/max(math.sqrt(v['before2']),1e-12),
               'n_parameters':v['n'],'max_abs_delta':v['max_abs']} for g,v in stats.items()}


def recorded_late_outcomes():
    roots=C_RESULTS/'diagnostics'
    found=[]
    for d in roots.glob('rootcause_suite_*/05_final_update_effect.csv'):
        try:
            with d.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            if len(rows)==20:found.append((d,rows))
        except (OSError,csv.Error):pass
    if not found:return None,None
    p,rs=max(found,key=lambda x:x[0].stat().st_mtime)
    return p,rs


def audit(out,seeds):
    out=Path(out)
    allrows=[]; details=[]; issues=[]
    prior_file, prior_rows=recorded_late_outcomes()
    late_by_seed={int(r['seed']):r for r in prior_rows} if prior_rows and all('seed' in r for r in prior_rows) else {}
    for seed in seeds:
        d,md,z_final=ensure_run(seed)
        ck=d/'checkpoints'
        pre=ck/f'agent_c_{PRIOR_STEPS[-1]}_steps.zip'
        if not pre.is_file():raise FileNotFoundError(f'Missing pre-final checkpoint for seed {seed}: {pre}')
        ps=load_policy_weights(pre)
        fs=load_policy_weights(z_final)
        delta=compare_weights(ps,fs)
        history=[]
        previous=None; previous_step=None
        for step in PRIOR_STEPS:
            path=ck/f'agent_c_{step}_steps.zip'
            if not path.is_file():
                issues.append(f'C seed {seed}: missing historical checkpoint {step}; baseline norm incomplete')
                previous=None; previous_step=None
                continue
            current=ps if step==PRIOR_STEPS[-1] else load_policy_weights(path)
            if previous is not None:
                diff=compare_weights(previous,current)
                history.append(diff)
                details.append({'seed':seed,'segment':f'{previous_step}_to_{step}',
                                'kind':'preceding_preupdate_to_preupdate',
                                'overall_delta_l2':diff['total']['delta_l2'],
                                'actor_lstm_delta_l2':diff.get('actor_lstm',{}).get('delta_l2'),
                                'critic_lstm_delta_l2':diff.get('critic_lstm',{}).get('delta_l2'),
                                'action_head_delta_l2':diff.get('action_head',{}).get('delta_l2')})
            previous=current;previous_step=step
        details.append({'seed':seed,'segment':'2007040_pre_to_final_post',
                        'kind':'final_optimizer_update',
                        'overall_delta_l2':delta['total']['delta_l2'],
                        'actor_lstm_delta_l2':delta.get('actor_lstm',{}).get('delta_l2'),
                        'critic_lstm_delta_l2':delta.get('critic_lstm',{}).get('delta_l2'),
                        'action_head_delta_l2':delta.get('action_head',{}).get('delta_l2')})
        prev_l2=[v['total']['delta_l2'] for v in history]
        row={'seed':seed,'checkpoint_pre_sha256':sha(pre),'checkpoint_final_sha256':sha(z_final),
             'prior_update_count':len(prev_l2),
             'final_update_abs_l2':delta['total']['delta_l2'],
             'prior_updates_median_abs_l2':statistics.median(prev_l2) if prev_l2 else None,
             'final_vs_prior_median_delta_ratio':delta['total']['delta_l2']/statistics.median(prev_l2) if prev_l2 and statistics.median(prev_l2)>0 else None,
             'total_relative_weight_change':delta['total']['relative_change'],
             'actor_lstm_relative_change':delta.get('actor_lstm',{}).get('relative_change'),
             'critic_lstm_relative_change':delta.get('critic_lstm',{}).get('relative_change'),
             'action_head_relative_change':delta.get('action_head',{}).get('relative_change'),
             'log_std_relative_change':delta.get('log_std',{}).get('relative_change'),
             'policy_parameter_count':delta['total']['n_parameters']}
        if seed in late_by_seed:
            recorded=late_by_seed[seed]
            # Preserve the original recorded fields with explicit prefix (no guessing field names).
            row.update({f'previous_audit_{k}':v for k,v in recorded.items() if k!='seed'})
        allrows.append(row)
        print('WEIGHTS',f'seed={seed:02d}',f'final/prior-median={row["final_vs_prior_median_delta_ratio"]}',
              f'actor_LSTM_relative={row["actor_lstm_relative_change"]:.5f}',flush=True)
        write_csv(out/'01_weight_deltas.csv',allrows)
        write_csv(out/'02_optimizer_step_norms.csv',details)
    write_json(out/'01_weight_summary.json',{'completed_seeds':len(allrows),
                'method':'policy.pth weights-only; 4 prior checkpoint-to-checkpoint update intervals and final pre-to-post',
                'prior_checkpoint_note':'Each periodic checkpoint is saved BEFORE its labeled rollout optimization. Adjacent periodic snapshots differ by one PPO update.',
                'late_outcome_ledger_path':str(prior_file) if prior_file else None,
                'missing_prior_checkpoints':issues,
                'mean_final_vs_prior_norm_ratio':mean_or_none(r['final_vs_prior_median_delta_ratio'] for r in allrows),
                'important_limit':'Weight change is a proxy for parameter movement, not a direct measure of policy KL or performance causality. Previous update intervals are adjacent but do not necessarily use identical data distributions.'})
    if issues:print('WARNING missing some prior checkpoints; retained partial measurements:',issues,flush=True)
    return allrows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--seeds',default='0-19')
    a=p.parse_args();audit(Path(a.out),seeds_from_string(a.seeds))
if __name__=='__main__':main()
