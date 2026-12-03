"""Shared guardrails. No simulator/model imports during the fast preflight."""
from __future__ import annotations
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent.parent
C_RESULTS = ROOT / 'results' / 'agent_c'
DIAGS = C_RESULTS / 'diagnostics'
C_NAME = 'c_lane12_lstm64_burst3_p30_2m_s{}'
B_NAME = 'b_lane12_burst3_p30_2m_s{}'
VAL_START, VAL_N, TEST_START = 1000, 50, 2000
PRE_STEP = 2_007_040
PRIOR_STEPS = [1_925_120, 1_945_600, 1_966_080, 1_986_560, 2_007_040]


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path: Path, rows):
    path = Path(path)
    rows = list(rows)
    if not rows:
        path.write_text('status\nno_rows\n', encoding='utf-8')
        return
    headers = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def sha(path: Path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda:f.read(1024*1024), b''):
            h.update(piece)
    return h.hexdigest()


def seeds_from_string(s):
    result=set()
    for part in s.split(','):
        part=part.strip()
        if not part: continue
        if '-' in part:
            a,b=part.split('-',1)
            lo,hi=int(a),int(b)
            if hi<lo:raise ValueError('Seed range must increase')
            result.update(range(lo,hi+1))
        else:result.add(int(part))
    if not result or any(x not in range(20) for x in result):
        raise ValueError('Only Agent C original training seeds 0..19 permitted')
    return sorted(result)


def episode_seeds(n):
    if not isinstance(n,int) or not 1 <= n <= VAL_N:
        raise ValueError('Only 1..50 existing VALIDATION scenario seeds allowed')
    result=list(range(VAL_START,VAL_START+n))
    if any(x>=TEST_START for x in result):raise RuntimeError('Reserved test overlap')
    return result


def cdir(seed):
    return C_RESULTS / C_NAME.format(seed)


def bdir(seed):
    name=B_NAME.format(seed)
    options=[ROOT / 'frozen' / 'agent_b_lane12_v1' / 'runs' / name,
             ROOT / 'results' / 'agent_b' / name]
    return next((p for p in options if (p/'run.json').is_file() and (p/'checkpoints'/'final.zip').is_file()),None)


def ensure_run(seed,checkpoint='final'):
    d=cdir(seed)
    md_path=d/'run.json'
    z=d/'checkpoints'/f'{checkpoint}.zip'
    if not md_path.is_file() or not z.is_file():
        raise FileNotFoundError(f'C seed {seed} metadata or {checkpoint} checkpoint missing: {d}')
    md=read_json(md_path)
    if md.get('status')!='complete' or md.get('actual_steps')!=PRE_STEP:
        raise RuntimeError(f'C seed {seed} is not an original completed 2,007,040-step model')
    if md.get('algorithm')!='RecurrentPPO' or md.get('policy')!='MlpLstmPolicy':
        raise RuntimeError(f'C seed {seed} unexpected algorithm/policy')
    if md.get('training_seed')!=seed:raise RuntimeError(f'C seed {seed} training seed mismatch')
    if md.get('splits',{}).get('validation')!=[1000,50] or md.get('splits',{}).get('test_reserved')!=[2000,100]:
        raise RuntimeError(f'C seed {seed} unknown scenario split format/values')
    return d, md, z


def ensure_b(seed):
    d=bdir(seed)
    if d is None:raise FileNotFoundError(f'No completed B seed {seed} run + final.zip in frozen/ or results/agent_b')
    md=read_json(d/'run.json')
    if md.get('actual_steps')!=PRE_STEP or md.get('status')!='complete':
        raise RuntimeError(f'B seed {seed} is not a completed controlled run')
    return d,md,d/'checkpoints'/'final.zip'


def mean_or_none(vals):
    vals=[float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return statistics.mean(vals) if vals else None


def get_stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def validate_name(s):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}',s):
        raise ValueError('Unsafe run name')
    return s


def fresh_session():
    DIAGS.mkdir(parents=True, exist_ok=True)
    d=DIAGS/f'rootcause_v3_{get_stamp()}'
    d.mkdir(exist_ok=False)
    return d
