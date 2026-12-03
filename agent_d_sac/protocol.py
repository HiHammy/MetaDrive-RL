"""Frozen Agent B/C task protocol for Agent D (feedforward SAC).

Never imports old PPO trainer or modifies any historical files.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results' / 'agent_d'
PACKAGE = Path(__file__).resolve().parent
PACKAGES = ('stable-baselines3', 'sb3-contrib', 'metadrive-simulator', 'gymnasium')
DROP_TRAIN_SEED_BASE = 1_000_033
DROP_EVAL_SEED_BASE = 2_000_033
DROP_FRACTION = 0.30
BURST_LENGTH = 3
MASK_VALUE = 0.5
TRAINING_SCENARIOS = (0, 500)
VALIDATION_SCENARIOS = tuple(range(1000, 1050))
RESERVED_SCENARIOS = (2000, 2099)
EVENTS = ('crash_vehicle', 'crash_object', 'crash_building', 'crash_human', 'crash_sidewalk', 'out_of_road')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str)+'\n', encoding='utf-8')
    tmp.replace(p)


def protocol_check(check_environment=False):
    """Lock experiment to original B/C task and frozen shared source hashes."""
    if Path.cwd().resolve() != ROOT.resolve():
        raise RuntimeError('Run launcher from project root: '+str(ROOT))
    from agent_c.agent_c_config import ENV_CONFIG, SPLITS, reference
    if SPLITS != {'train': [0,500], 'validation': [1000,50], 'test_reserved': [2000,100]}:
        raise RuntimeError('Frozen scenario splits differ from approved protocol')
    if reference.get('status') != 'complete' or reference.get('seed') != 0:
        raise RuntimeError('Frozen B seed-0 reference metadata invalid')
    dropout_reference = reference.get('lane_state_dropout', {})
    expected_dropout = {
        'masked_indices':[1,2], 'mask_value':0.5, 'target_decision_fraction':0.3,
        'burst_length_decisions':3, 'independent_rng_seed':1_000_033}
    if any(dropout_reference.get(k)!=v for k,v in expected_dropout.items()):
        raise RuntimeError('Frozen B observation corruption differs from approved protocol')
    if ENV_CONFIG.get('horizon') != 1000 or ENV_CONFIG.get('map') != 3:
        raise RuntimeError('Frozen B MetaDrive task has unexpectedly changed')
    # B reference metadata may use different source-hash layouts than C; the C run
    # explicitly stores both required shared-source hashes.
    c_run = ROOT/'results'/'agent_c'/'c_lane12_lstm64_burst3_p30_2m_s0'/'run.json'
    if not c_run.is_file():
        raise FileNotFoundError('Missing original C run metadata: '+str(c_run))
    c_meta = read_json(c_run)
    if (c_meta.get('kind') != 'agent_c_recurrent_ppo_lane12_v1' or
        c_meta.get('status') != 'complete' or c_meta.get('env_overrides') != ENV_CONFIG or
        c_meta.get('splits') != SPLITS):
        raise RuntimeError('Agent C historical metadata does not match frozen Agent B task')
    hashes = c_meta.get('frozen_source_hashes',{})
    if set(hashes) != {'agent_b_env.py','lane_state_dropout.py'}:
        raise RuntimeError('Historical run missing exact shared source hashes')
    checked = {}
    for name, expected in hashes.items():
        path = ROOT/'agent_b'/name
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError('Existing shared training source changed: '+str(path))
        checked[name] = expected
    v = {name: metadata.version(name) for name in PACKAGES}
    for key, required in {'stable-baselines3':'2.5.0', 'sb3-contrib':'2.5.0',
                          'metadrive-simulator':'0.4.3','gymnasium':'1.0.0'}.items():
        if v[key] != required:
            raise RuntimeError(f'Package mismatch {key}: expected {required}, installed {v[key]}')
    plan = {'env_config':deepcopy(ENV_CONFIG),'splits':deepcopy(SPLITS),
            'dropout':{'indices':[1,2], 'replacement':MASK_VALUE,
                       'target_fraction':DROP_FRACTION, 'burst_length':BURST_LENGTH,
                       'training_rng_base':DROP_TRAIN_SEED_BASE,
                       'evaluation_rng_base':DROP_EVAL_SEED_BASE},
            'shared_source_hashes':checked, 'versions':v,
            'frozen_b_reference_run_sha256':sha(ROOT/'frozen'/'agent_b_lane12_v1'/'runs'/'b_lane12_burst3_p30_2m_s0'/'run.json'),
            'frozen_c_run_sha256':sha(c_run),
            'diagnostic_source_hashes':{p.name:sha(p) for p in PACKAGE.glob('*.py')},
            'reserved_final_test':'2000..2099 NEVER USED'}
    if check_environment:
        from agent_b.agent_b_env import AgentBMetaDriveEnv
        from agent_b.lane_state_dropout import LaneStateBurstDropout
        config = deepcopy(ENV_CONFIG)
        config.update(start_seed=1000, num_scenarios=50)
        env = LaneStateBurstDropout(AgentBMetaDriveEnv(config), target_fraction=0.3,
                                   burst_length=BURST_LENGTH, rng_seed=DROP_EVAL_SEED_BASE,
                                   mask_value=MASK_VALUE)
        try:
            if tuple(env.observation_space.shape)!=(275,) or tuple(env.action_space.shape)!=(2,):
                raise RuntimeError('Task dimensions changed; expected observation=(275,), action=(2,)')
        finally:
            env.close()
    return plan


def new_run(seed, steps, kind):
    if seed not in range(20) or not 1000 <= steps <= 2_007_040:
        raise ValueError('Training seed must be 0..19, steps 1000..2007040')
    RESULTS.mkdir(parents=True, exist_ok=True)
    name=f'd_sac_lane12_p30_{steps}_s{seed}_{kind}_{now()}'
    directory=RESULTS/name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def checked_existing_run(name):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Run must be its safe directory name under results/agent_d')
    path=RESULTS/name
    meta=path/'run.json'
    if not meta.is_file():
        raise FileNotFoundError('Missing SAC run metadata: '+str(meta))
    m=read_json(meta)
    if m.get('algorithm')!='SAC' or m.get('policy')!='MlpPolicy':
        raise RuntimeError('Selected run is not an Agent D SAC run')
    model=path/'checkpoints'/'final.zip'
    if m.get('status')!='trained' and m.get('status')!='complete':
        raise RuntimeError('Run not trained; check status before evaluation')
    if not model.is_file() or sha(model)!=m.get('final_checkpoint_sha256'):
        raise RuntimeError('Model checkpoint missing or SHA-256 drift')
    for filename,digest in m['protocol']['shared_source_hashes'].items():
        if not (ROOT/'agent_b'/filename).is_file() or sha(ROOT/'agent_b'/filename)!=digest:
            raise RuntimeError('Shared training source changed since SAC run')
    for filename,digest in m['protocol'].get('diagnostic_source_hashes',{}).items():
        if not (PACKAGE/filename).is_file() or sha(PACKAGE/filename)!=digest:
            raise RuntimeError('Agent D diagnostic source changed since SAC run')
    return path,m
