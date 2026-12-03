r"""Evaluation-only shim around the ORIGINAL agent_c.evaluate_agent_c CLI.

It changes just one thing: RecurrentPPO.predict is given an empty LSTM state
and episode_start=True on EVERY policy decision. It otherwise invokes the
original validator/environment/dropout/seeding/episode/summary code unchanged.
No model learning or model-file writing occurs.

Example (from MetaDriveRL project root):
  .\.venv\Scripts\python.exe -m agent_c.eval_memory_reset --run c_lane12_lstm64_burst3_p30_2m_s0 --checkpoint final --episodes 50 --dropout-fraction 0.30
"""

import argparse
import hashlib
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
import agent_c.evaluate_agent_c as original


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main():
    # Read --run from the same command line without interfering with the old CLI.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', required=True)
    args, _ = parser.parse_known_args()
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,99}', args.run):
        raise ValueError('Unsafe run name')

    # Fail closed if the original evaluator no longer uses model.predict with
    # recurrent state and episode_start flags. Never silently patch the wrong API.
    source = inspect.getsource(original.collect_episode)
    if 'model.predict(' not in source or 'episode_start=' not in source or 'state=' not in source:
        raise RuntimeError('Original Agent C evaluator changed: review the memory-reset shim before use')

    eval_root = Path(original.RESULTS) / args.run / 'evaluation_lane_state'
    existing = set(eval_root.iterdir()) if eval_root.is_dir() else set()

    saved_predict = RecurrentPPO.predict
    counts = {'predict_calls': 0, 'reset_forced': 0}

    def predict_without_retained_memory(self, observation, state=None, episode_start=None,
                                        deterministic=False, **kwargs):
        if episode_start is None:
            raise RuntimeError('Missing episode_start in recurrent evaluator; refusing to guess')
        starts = np.asarray(episode_start, dtype=bool)
        if starts.shape != (1,):
            raise RuntimeError(f'Expected one evaluation environment; got episode_start shape {starts.shape}')
        counts['predict_calls'] += 1
        counts['reset_forced'] += 1
        # Both hidden AND cell state are discarded, and reset flag is asserted.
        return saved_predict(self, observation, state=None,
                             episode_start=np.ones_like(starts, dtype=bool),
                             deterministic=deterministic, **kwargs)

    RecurrentPPO.predict = predict_without_retained_memory
    try:
        # Original source still performs its metadata/hash/version checks,
        # validation-only scenario selection, identical masking, and CSV output.
        original.main()
    finally:
        RecurrentPPO.predict = saved_predict

    created = sorted(set(eval_root.iterdir()) - existing)
    created = [p for p in created if p.is_dir()]
    if len(created) != 1 or counts['predict_calls'] == 0:
        raise RuntimeError(f'Expected one new evaluation and >=1 model.predict call; got {len(created)}, {counts}')

    initial_dir = created[0]
    renamed_dir = initial_dir.with_name(initial_dir.name + '_RESET_EVERY_DECISION')
    if renamed_dir.exists():
        raise FileExistsError(f'Refusing to overwrite: {renamed_dir}')
    initial_dir.rename(renamed_dir)

    record_file = renamed_dir / 'evaluation.json'
    record = json.loads(record_file.read_text(encoding='utf-8'))
    if record.get('status') != 'complete':
        raise RuntimeError('Original evaluator did not complete; refusing to mark this reset test as valid')
    record['lstm_handling'] = (
        'EVALUATION-ONLY INTERVENTION: discard hidden and cell state before '
        'EVERY policy decision; force episode_start=True at every decision'
    )
    record['memory_reset_intervention'] = {
        'name': 'reset_every_decision',
        'training_performed': False,
        'saved_weights_modified': False,
        'policy_predict_calls': counts['predict_calls'],
        'intervention_script_sha256': sha256(Path(__file__).resolve()),
        'original_evaluator_sha256': sha256(Path(original.__file__).resolve()),
    }
    record_file.write_text(json.dumps(record, indent=2, default=str) + '\n', encoding='utf-8')
    shutil.copy2(Path(__file__).resolve(), renamed_dir / 'eval_memory_reset.py')

    print('MEMORY SHIM VERIFIED: all {} decisions used empty recurrent state'.format(counts['predict_calls']), flush=True)
    print(f'Memory-reset validation saved: {renamed_dir}', flush=True)


if __name__ == '__main__':
    main()
