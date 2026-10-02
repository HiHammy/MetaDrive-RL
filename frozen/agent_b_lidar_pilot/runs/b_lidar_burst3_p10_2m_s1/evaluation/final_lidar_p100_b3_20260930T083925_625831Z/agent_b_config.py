"""Development configuration, not the frozen research experiment."""
from copy import deepcopy
import csv
import importlib.metadata
import json
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'results' / 'agent_b'
# SPLITS = {'train': [0, 100], 'validation': [1000, 50], 'test_reserved': [2000, 100]} original

SPLITS = {
    'train': [0,500],
    'validation': [1000, 50],
    'test_reserved': [2000, 100],
}
ENV_CONFIG = {

    'agent_configs': {
    'default_agent': {
        'use_special_color': True,
        'spawn_lane_index': ('>', '>>', 0),
        'max_speed_km_h': 30,  # Frozen Agent A effective training speed
    },
},
    'use_render': False,
    'map': 3,
    'traffic_density': 0.10,

    'horizon': 1000,
    'decision_repeat': 5,
    'physics_world_step_size': 0.02,

    'driving_reward': 1.0,
    'speed_reward': 0.1,
    'success_reward': 100.0,

    'out_of_road_penalty': 5.0,
    'crash_vehicle_penalty': 5.0,
    'crash_object_penalty': 5.0,

    'use_lateral_reward': True,

    'out_of_road_done': True,




    # Added explicitly after diagnosing false out_of_road terminations on generated
    # perpendicular solid-white road markings. MetaDrive's default
    # on_continuous_line_done=True can terminate an episode on solid-line contact
    # even while the vehicle is still on_lane=True. We disable line-contact
    # termination here but keep out_of_road_done=True so genuine lane departure
    # still ends the episode. This is a project-specific override, not the default
    # MetaDrive behavior.
    'on_continuous_line_done': False,







    'crash_vehicle_done': True,
    'crash_object_done': True,

    'truncate_as_terminate': False,
    'log_level': 30,

    'vehicle_config': {
        # 'max_speed_km_h': 40, tried this but its not valid 

        'lidar': {
            'num_lasers': 240,
            'distance': 50,
            'num_others': 4,
            'gaussian_noise': 0.0,
            'dropout_prob': 0.0,
            'add_others_navi': False,
        },

        'side_detector': {
            'num_lasers': 0,
            'gaussian_noise': 0.0,
            'dropout_prob': 0.0,
        },

        'lane_line_detector': {
            'num_lasers': 0,
            'gaussian_noise': 0.0,
            'dropout_prob': 0.0,
        },
    },
}
PPO_CONFIG = {
    'learning_rate': 0.0003,
    #'learning_rate': 0.0001,
    #'learning_rate': 0.0002,
    'n_steps': 20480,
    'batch_size': 256,
    #'batch_size': 64
    'n_epochs': 10,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.0,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'normalize_advantage': True,

    'policy_kwargs': {
        'net_arch': {
            'pi': [64, 64],
            'vf': [64, 64],
        },
    },
}
PACKAGES = ('metadrive-simulator', 'stable-baselines3', 'gymnasium', 'torch', 'numpy')
EVENTS = ('crash_vehicle', 'crash_object', 'crash_building', 'crash_human',
          'crash_sidewalk', 'out_of_road')


def environment_config(split, base=None, splits=None):
    config = deepcopy(ENV_CONFIG if base is None else base)
    start, count = (SPLITS if splits is None else splits)[split]
    config.update(start_seed=start, num_scenarios=count)
    return config


def run_path(name):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('Run name must contain only letters, numbers, underscores or hyphens.')
    return RESULTS / name


def versions():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {p: importlib.metadata.version(p) for p in PACKAGES}}


def write_json(path, data):
    with Path(path).open('w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, default=str)


def validate_spaces(env):
    if env.observation_space.shape != (275,) or env.action_space.shape != (2,):
        raise ValueError(f'Unexpected spaces: {env.observation_space}, {env.action_space}')


def episode(env, predict, seed, horizon):
    obs, _ = env.reset(seed=seed)
    flags = {event: False for event in EVENTS}
    total = 0.0
    for step in range(1, horizon + 1):
        obs, reward, terminated, truncated, info = env.step(predict(obs))
        total += float(reward)
        for event in EVENTS:
            flags[event] |= bool(info.get(event, False))
        if terminated or truncated:
            if 'route_completion' not in info:
                raise KeyError('Missing route_completion: do not silently record a false zero.')
            return {'scenario_seed': seed, 'success': bool(info.get('arrive_dest', False)),
                    **flags, 'any_collision': any(flags[e] for e in EVENTS if e.startswith('crash_')),
                    'route_completion': float(info['route_completion']),
                    'episode_reward': total, 'episode_length': step,
                    'terminated': bool(terminated), 'truncated': bool(truncated),
                    'max_step': bool(info.get('max_step', False))}
    raise RuntimeError('Environment did not end at the configured horizon.')


def summarize(rows):
    if not rows:
        raise ValueError('No evaluation episodes collected.')
    mean = lambda key: sum(float(r[key]) for r in rows) / len(rows)
    return {'episodes': len(rows), 'success_rate': mean('success'),
            'vehicle_collision_rate': mean('crash_vehicle'),
            'any_collision_rate': mean('any_collision'), 'off_road_rate': mean('out_of_road'),
            'mean_route_completion': mean('route_completion'),
            'mean_episode_reward': mean('episode_reward'),
            'mean_episode_length': mean('episode_length'), 'truncation_rate': mean('truncated')}
