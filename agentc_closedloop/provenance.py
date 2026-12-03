"""Strict input/split/source validation. Safe to import without MetaDrive."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import importlib.metadata as pkgmeta
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'results' / 'agent_c'
DIAGNOSTICS = BASE / 'diagnostics'
NAME = 'c_lane12_lstm64_burst3_p30_2m_s{}'
PRE = 'agent_c_2007040_steps'
POST = 'final'
VALIDATION = tuple(range(1000, 1050))
DROP_SEED_BASE = 2_000_033
ALLOWED = (0.0, 0.30)
EVENTS = ('crash_vehicle', 'crash_object', 'crash_building', 'crash_human', 'crash_sidewalk', 'out_of_road')


def now():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda: f.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')
    tmp.replace(p)


def parse_seeds(value):
    result = set()
    for chunk in value.split(','):
        chunk=chunk.strip()
        if not chunk: continue
        if '-' in chunk:
            a,b=chunk.split('-',1)
            a,b=int(a),int(b)
            if a>b: raise ValueError('Training-seed ranges must increase')
            result.update(range(a,b+1))
        else: result.add(int(chunk))
    if not result or not result.issubset(set(range(20))):
        raise ValueError('Training seeds must be drawn from 0..19')
    return sorted(result)


def scenario_seeds(count):
    if not isinstance(count,int) or not (1<=count<=50):
        raise ValueError('Episodes must be 1..50')
    return list(VALIDATION[:count])


def checked_run(seed, hashes=True):
    folder=BASE/NAME.format(seed)
    meta=folder/'run.json'
    pre=folder/'checkpoints'/f'{PRE}.zip'
    post=folder/'checkpoints'/'final.zip'
    if not (meta.is_file() and pre.is_file() and post.is_file()):
        raise FileNotFoundError(f'Seed {seed} missing original metadata/pre/post checkpoint in {folder}')
    md=read_json(meta)
    if (md.get('kind')!='agent_c_recurrent_ppo_lane12_v1' or
        md.get('status')!='complete' or md.get('training_seed')!=seed or
        md.get('actual_steps')!=2_007_040 or
        md.get('algorithm')!='RecurrentPPO' or md.get('policy')!='MlpLstmPolicy'):
        raise RuntimeError(f'Seed {seed}: not an original completed Agent C run')
    if (md.get('splits',{}).get('train')!=[0,500] or
        md.get('splits',{}).get('validation')!=[1000,50] or
        md.get('splits',{}).get('test_reserved')!=[2000,100]):
        raise RuntimeError(f'Seed {seed}: original splits not exactly expected: {md.get("splits")}')
    if md.get('lane_state_dropout')!={'indices':[1,2], 'mask_value':0.5,
                                     'target_fraction':0.3, 'burst_length':3}:
        raise RuntimeError(f'Seed {seed}: original dropout training configuration drift')
    from agent_c.agent_c_config import ENV_CONFIG, SPLITS
    if md.get('env_overrides')!=ENV_CONFIG or md.get('splits')!=SPLITS:
        raise RuntimeError(f'Seed {seed}: config changed since frozen training')
    if md.get('frozen_source_hashes',{}) and set(md['frozen_source_hashes'])!={'agent_b_env.py','lane_state_dropout.py'}:
        raise RuntimeError(f'Seed {seed}: shared source provenance incomplete/unexpected')
    if set(md.get('frozen_source_hashes',{})) != {'agent_b_env.py','lane_state_dropout.py'}:
        raise RuntimeError(f'Seed {seed}: missing original B source hashes')
    for filename, digest in md['frozen_source_hashes'].items():
        actual=ROOT/'agent_b'/filename
        if not actual.is_file() or sha(actual)!=digest:
            raise RuntimeError(f'Seed {seed}: shared source drift {filename}')
    for filename in ('agent_c_config.py','agent_c_env.py'):
        src=folder/'source'/filename
        current=ROOT/'agent_c'/filename
        if not src.is_file() or not current.is_file() or sha(src)!=sha(current):
            raise RuntimeError(f'Seed {seed}: Agent C frozen source drift {filename}')
    versions={k:pkgmeta.version(k) for k in ('stable-baselines3','sb3-contrib','metadrive-simulator','gymnasium')}
    if versions['stable-baselines3']!='2.5.0' or versions['sb3-contrib']!='2.5.0':
        raise RuntimeError('Require SB3 and sb3-contrib 2.5.0')
    for k,v in versions.items():
        if md.get('versions',{}).get(k)!=v:
            raise RuntimeError(f'Seed {seed}: version mismatch {k}; trained {md.get("versions",{}).get(k)} vs installed {v}')
    # Evaluation module is intentionally not modified. Check all other controlled source before a single sim step.
    return {'seed':seed, 'folder':str(folder), 'run_json_sha256':sha(meta),
            'pre_checkpoint':str(pre),'post_checkpoint':str(post),
            'pre_sha256':sha(pre) if hashes else None,
            'post_sha256':sha(post) if hashes else None,
            'env_config':md['env_overrides'], 'horizon':md['env_overrides']['horizon'],
            'versions':versions}


def prepare(seeds,episodes):
    if ROOT.resolve()!=Path.cwd().resolve():
        raise RuntimeError(f'Run from project root {ROOT}; current directory {Path.cwd()}')
    if not (ROOT/'agent_c'/'evaluate_agent_c.py').is_file():
        raise FileNotFoundError('Original evaluator missing')
    vals=scenario_seeds(episodes)
    runs=[checked_run(i) for i in seeds]
    envs=[r['env_config'] for r in runs]
    if any(x!=envs[0] for x in envs):
        raise RuntimeError('Selected Agent C runs were not trained with identical environments')
    return {'root':str(ROOT),'seeds':seeds,'scenario_seeds':vals,
            'conditions':[{'dropout':0.0,'checkpoint':PRE},{'dropout':0.0,'checkpoint':POST},
                          {'dropout':0.3,'checkpoint':PRE},{'dropout':0.3,'checkpoint':POST}],
            'reserved_test':'2000..2099 NEVER accessed',
            'runs':runs,'original_source_unchanged':True,
            'evaluator_sha256':sha(ROOT/'agent_c'/'evaluate_agent_c.py'),
            'diagnostic_source_sha256':{p.name:sha(p) for p in Path(__file__).resolve().parent.glob('*.py')}}


def validate_resume(current,old):
    # All critical simulation inputs and script bytes remain locked across resume.
    for k in ('root','seeds','scenario_seeds','conditions','runs','evaluator_sha256','diagnostic_source_sha256'):
        if current.get(k)!=old.get(k):
            raise RuntimeError(f'Cannot resume: experiment provenance changed: {k}')


def fresh_session():
    DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
    p=DIAGNOSTICS/('closedloop_v4_'+now())
    p.mkdir(exist_ok=False)
    return p


def existing_session(name):
    if not re.fullmatch(r'closedloop_v4_[A-Za-z0-9_]+',name):
        raise ValueError('Session must be its directory name (closedloop_v4_...)')
    p=DIAGNOSTICS/name
    if not p.is_dir() or not (p/'manifest.json').is_file():
        raise FileNotFoundError('Unknown V4 session: '+str(p))
    return p


def latest_session():
    matches=sorted((p for p in DIAGNOSTICS.glob('closedloop_v4_*') if p.is_dir() and (p/'manifest.json').is_file()),
                   key=lambda p:p.name,reverse=True)
    if not matches:raise FileNotFoundError('No completed/partial V4 session yet')
    return matches[0]
