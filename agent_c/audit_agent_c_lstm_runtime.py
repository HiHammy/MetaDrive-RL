"""Read-only audit of Agent C's RecurrentPPO state handling and provenance.

From C:\\Projects\\MetaDriveRL:
  .\\.venv\\Scripts\\python.exe -m agent_c.audit_agent_c_lstm_runtime

This does not train, modify saved checkpoints, or use final-test scenarios.
It writes a timestamped JSON report under results/agent_c/diagnostics/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import traceback

import numpy as np
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from stable_baselines3.common.monitor import Monitor

from agent_b.agent_b_env import AgentBMetaDriveEnv
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_c.agent_c_config import PROJECT_ROOT, RESULTS, SPLITS, environment_config
from agent_c.agent_c_env import AgentCTrainingEnv

RUN_NAME = 'c_lane12_lstm64_burst3_p30_2m_s{seed}'
CHECKPOINTS = [
    (0, 'agent_c_1433600_steps', 1_433_600),
    (0, 'final', 2_007_040),
    (1, 'final', 2_007_040),
]
SOURCE_FILES = ('train_agent_c.py', 'agent_c_config.py', 'agent_c_env.py',
                'agent_b_env.py', 'lane_state_dropout.py')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    report_dir = RESULTS / 'diagnostics'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f'lstm_runtime_audit_{stamp}.json'
    report = {
        'purpose': 'Training and evaluation LSTM runtime/provenance audit, no optimization',
        'reserved_test_scenarios_used': False,
        'scenario': 1000,
        'status': 'started',
        'checks': [],
        'models': [],
        'warnings': [],
    }

    def check(message: str, condition: bool, detail=None):
        report['checks'].append({'check': message, 'passed': bool(condition), 'detail': detail})
        print(f"{'PASS' if condition else 'FAIL'} | {message}", flush=True)
        if not condition:
            raise RuntimeError(f'Audit check failed: {message}; detail={detail}')

    try:
        versions = {p: importlib.metadata.version(p) for p in
                    ('sb3-contrib', 'stable-baselines3', 'metadrive-simulator', 'gymnasium')}
        report['versions'] = versions
        print('AGENT C LSTM RUNTIME AUDIT', flush=True)
        check('SB3 and sb3-contrib are the trained 2.5.0 versions',
              versions['sb3-contrib'] == versions['stable-baselines3'] == '2.5.0', versions)
        collect_src = inspect.getsource(RecurrentPPO.collect_rollouts)
        sequence_src = inspect.getsource(RecurrentActorCriticPolicy._process_sequence)
        check('Installed RecurrentPPO consumes episode-start indicators',
              'self._last_episode_starts' in collect_src and 'episode_starts' in collect_src)
        check('Installed RecurrentPPO passes completed-episode indicators to next step',
              'self._last_episode_starts = dones' in collect_src)
        check('Installed recurrent policy contains episode-reset handling',
              'episode_starts' in sequence_src and 'lstm_states' in sequence_src)

        train_env = None
        val_env = None
        try:
            train_base = AgentCTrainingEnv(environment_config('train'), training_seed=0)
            train_dropout = LaneStateBurstDropout(
                train_base, target_fraction=0.30, burst_length=3,
                rng_seed=1_000_033, mask_value=0.5,
            )
            train_env = Monitor(train_dropout)
            training_scenarios = []
            for _ in range(4):
                observation, _ = train_env.reset()
                training_scenarios.append(int(train_base.last_scenario_seed))
                check('Training reset returns finite 275-D observations',
                      observation.shape == (275,) and np.all(np.isfinite(observation)))
            report['training_scenario_sample'] = training_scenarios
            check('Implicit training resets use only scenario seeds 0–499',
                  all(0 <= seed < 500 for seed in training_scenarios), training_scenarios)
        finally:
            if train_env is not None:
                train_env.close()

        validation_start, validation_count = SPLITS['validation']
        test_start, test_count = SPLITS['test_reserved']
        check('Test split is separate from validation split',
              not any(test_start <= s < test_start + test_count
                      for s in range(validation_start, validation_start + validation_count)))
        check('Audit scenario 1000 is validation-only',
              validation_start <= 1000 < validation_start + validation_count
              and not test_start <= 1000 < test_start + test_count)
        try:
            val_env = AgentBMetaDriveEnv(environment_config('validation'))
            observation, _ = val_env.reset(seed=1000)
            observation = np.asarray(observation, dtype=np.float32)
            check('Validation observation shape and finite values',
                  observation.shape == (275,) and bool(np.all(np.isfinite(observation))))
        finally:
            if val_env is not None:
                val_env.close()

        for seed, ckpt_name, expected_steps in CHECKPOINTS:
            run_dir = RESULTS / RUN_NAME.format(seed=seed)
            meta_path = run_dir / 'run.json'
            ckpt_path = run_dir / 'checkpoints' / (ckpt_name + '.zip')
            check(f'Seed {seed}, checkpoint {ckpt_name} exists',
                  meta_path.is_file() and ckpt_path.is_file())
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            check(f'Seed {seed} run completed with correct training seed',
                  meta.get('status') == 'complete' and meta.get('training_seed') == seed)
            check(f'Seed {seed} stored train/evaluation splits match the reference',
                  meta.get('splits') == SPLITS)
            check(f'Seed {seed} original mask and burst recipe',
                  meta.get('lane_state_dropout') == {
                      'indices': [1, 2], 'mask_value': 0.5,
                      'target_fraction': 0.3, 'burst_length': 3,
                  })
            check(f'Seed {seed} run uses MlpLstmPolicy, separate actor/critic LSTM',
                  meta.get('algorithm') == 'RecurrentPPO'
                  and meta.get('policy') == 'MlpLstmPolicy'
                  and meta.get('effective_ppo', {}).get('policy_kwargs', {}).get('lstm_hidden_size') == 64
                  and meta.get('effective_ppo', {}).get('policy_kwargs', {}).get('shared_lstm') is False
                  and meta.get('effective_ppo', {}).get('policy_kwargs', {}).get('enable_critic_lstm') is True)
            check(f'Seed {seed} shared B environment/dropout source hashes intact',
                  all(sha256(PROJECT_ROOT / 'agent_b' / name) == expected_hash
                      for name, expected_hash in meta.get('frozen_source_hashes', {}).items())
                  and set(meta.get('frozen_source_hashes', {})) ==
                  {'agent_b_env.py', 'lane_state_dropout.py'})
            source_state = {}
            for name in SOURCE_FILES:
                active = (PROJECT_ROOT / ('agent_b' if name.startswith('agent_b')
                                          or name == 'lane_state_dropout.py' else 'agent_c') / name)
                archived = run_dir / 'source' / name
                source_state[name] = {
                    'run_snapshot_exists': archived.is_file(),
                    'current_exists': active.is_file(),
                    'matches_current': archived.is_file() and active.is_file()
                                       and sha256(archived) == sha256(active),
                }
                if not source_state[name]['matches_current']:
                    report['warnings'].append(f'Seed {seed}: training snapshot differs from active {name}')
            model = RecurrentPPO.load(str(ckpt_path), device='cpu')
            check(f'{seed}/{ckpt_name} saved environment steps as expected',
                  int(model.num_timesteps) == expected_steps,
                  {'found': int(model.num_timesteps), 'expected': expected_steps})
            check(f'{seed}/{ckpt_name} observation/action dimensions',
                  model.observation_space.shape == (275,) and model.action_space.shape == (2,))
            actor = model.policy.lstm_actor
            critic = model.policy.lstm_critic
            check(f'{seed}/{ckpt_name} LSTM structure 64x1 and separate critic',
                  actor.hidden_size == 64 and actor.num_layers == 1
                  and critic is not None and critic.hidden_size == 64 and critic.num_layers == 1)

            start = np.array([True], dtype=bool)
            continuation = np.array([False], dtype=bool)
            first_action, first_state = model.predict(observation, state=None,
                                                       episode_start=start, deterministic=True)
            check(f'{seed}/{ckpt_name} recurrent state finite and correct shape',
                  first_action.shape == (2,) and len(first_state) == 2
                  and all(s.shape == (1, 1, 64) and np.isfinite(s).all()
                          for s in first_state))
            # Artificially accumulated memory from the same static observation.
            # This isolates predict/reset semantics, not driving ability.
            carry_state = first_state
            action_no_reset = first_action
            for _ in range(12):
                action_no_reset, carry_state = model.predict(
                    observation, state=carry_state, episode_start=continuation,
                    deterministic=True,
                )
            action_after_reset, state_after_reset = model.predict(
                observation, state=carry_state, episode_start=start, deterministic=True,
            )
            action_explicit_fresh, state_explicit_fresh = model.predict(
                observation, state=None, episode_start=start, deterministic=True,
            )
            reset_delta = float(np.max(np.abs(action_after_reset - action_explicit_fresh)))
            reset_state_delta = max(float(np.max(np.abs(a - b)))
                                    for a, b in zip(state_after_reset, state_explicit_fresh))
            check(f'{seed}/{ckpt_name} episode_start=True erases stale recurrent state',
                  np.allclose(action_after_reset, action_explicit_fresh, rtol=1e-6, atol=1e-6)
                  and all(np.allclose(a, b, rtol=1e-6, atol=1e-6)
                          for a, b in zip(state_after_reset, state_explicit_fresh)),
                  {'max_action_delta': reset_delta, 'max_state_delta': reset_state_delta})
            no_reset_delta = float(np.max(np.abs(action_no_reset - first_action)))
            model_record = {
                'seed': seed, 'checkpoint': ckpt_name,
                'checkpoint_sha256': sha256(ckpt_path),
                'saved_training_steps': int(model.num_timesteps),
                'source_snapshots': source_state,
                'initial_action': first_action.tolist(),
                'action_after_12_continuations': action_no_reset.tolist(),
                'max_action_change_with_carry': no_reset_delta,
                'max_action_delta_after_forced_episode_reset': reset_delta,
                'max_state_delta_after_forced_episode_reset': reset_state_delta,
            }
            report['models'].append(model_record)
            print(f'INFO | {seed}/{ckpt_name}: carry action change={no_reset_delta:.6f}, '
                  f'forced reset error={reset_delta:.2e}', flush=True)

        report['status'] = 'pass'
    except BaseException as error:
        report['status'] = 'fail'
        report['error'] = str(error)
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f'\nAUDIT SUMMARY: {report["status"].upper()}', flush=True)
        print(f'Warnings: {len(report["warnings"])}', flush=True)
        for warning in report['warnings']:
            print(f'WARNING | {warning}', flush=True)
        print(f'AUDIT REPORT: {report_path}', flush=True)


if __name__ == '__main__':
    main()
