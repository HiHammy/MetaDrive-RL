"""Add a truthful binary missingness flag to the ORIGINAL fixed-value lane dropout.

The first 275 inputs, outage RNG, probabilities, and burst timing are identical
in implementation to the frozen LaneStateBurstDropout. The 276th input is 1
if the two lane readings were replaced for this policy decision, else 0.

True readings are kept only in bounded evaluation diagnostics and NEVER supplied
to the policy during an outage. Do not treat simulator truth as a policy feature.
"""
import csv
from pathlib import Path
import numpy as np
import gymnasium as gym
from agent_b.lane_state_dropout import LaneStateBurstDropout

class LaneStateBurstWithFlag(LaneStateBurstDropout):
    def __init__(self, env, *, target_fraction, burst_length, rng_seed,
                 mask_value=0.5, trace_limit=0):
        super().__init__(env, target_fraction=target_fraction,
                         burst_length=burst_length, rng_seed=rng_seed,
                         mask_value=mask_value)
        old = self.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([np.asarray(old.low), np.array([0], dtype=old.dtype)]),
            high=np.concatenate([np.asarray(old.high), np.array([1], dtype=old.dtype)]),
            dtype=old.dtype,
        )
        if self.observation_space.shape != (276,):
            raise RuntimeError('Expected 276 inputs after adding missingness flag')
        self.trace_limit = int(trace_limit)
        self.trace = []
        self.masked_true_abs_error_sum = 0.0
        self.masked_true_abs_error_count = 0
        self.real_near_half_count = np.zeros(2, dtype=np.int64)
        self.real_sample_count = 0

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            # Terminal observation cannot be used for a policy decision, but its
            # shape must still agree with the declared 276D Gym space.
            raw = np.asarray(observation, dtype=self.observation_space.dtype)
            if raw.shape != (275,):
                raise RuntimeError(f'Expected original terminal 275D observation, got {raw.shape}')
            terminal_obs = np.concatenate([raw, np.array([0], dtype=self.observation_space.dtype)])
            return terminal_obs, reward, terminated, truncated, info
        return self._mask_policy_observation(observation), reward, terminated, truncated, info

    def _mask_policy_observation(self, observation):
        raw = np.asarray(observation)
        if raw.shape != (275,):
            raise RuntimeError(f'Expected 275 original inputs, found {raw.shape}')
        true_lane = np.array(raw[[1, 2]], dtype=np.float64, copy=True)
        before = self.masked_decisions
        policy_obs = super()._mask_policy_observation(observation)
        missing = int(self.masked_decisions > before)
        if missing not in (0, 1):
            raise RuntimeError('Dropout accounting error')
        self.real_sample_count += 1
        self.real_near_half_count += (np.abs(true_lane - 0.5) <= 0.02).astype(np.int64)
        if missing:
            self.masked_true_abs_error_sum += float(np.abs(true_lane - self.mask_value).sum())
            self.masked_true_abs_error_count += 2
        result = np.concatenate([
            np.asarray(policy_obs, dtype=self.observation_space.dtype),
            np.array([missing], dtype=self.observation_space.dtype),
        ])
        if self.trace_limit and len(self.trace) < self.trace_limit:
            self.trace.append({
                'policy_decision': self.policy_decisions,
                'flag_missing': missing,
                'true_index_1': float(true_lane[0]),
                'policy_index_1': float(result[1]),
                'true_index_2': float(true_lane[1]),
                'policy_index_2': float(result[2]),
            })
        return result

    def diagnostics(self):
        return {
            'observed_policy_decisions': self.real_sample_count,
            'true_near_0p5_tolerance': 0.02,
            'true_index_1_near_0p5_fraction': float(self.real_near_half_count[0] / self.real_sample_count) if self.real_sample_count else 0.0,
            'true_index_2_near_0p5_fraction': float(self.real_near_half_count[1] / self.real_sample_count) if self.real_sample_count else 0.0,
            'masked_mean_absolute_replacement_error': float(self.masked_true_abs_error_sum / self.masked_true_abs_error_count) if self.masked_true_abs_error_count else 0.0,
            'trace_rows_saved': len(self.trace),
            'masked_policy_decisions': self.masked_decisions,
            'trace_sampling': 'first N policy decisions in evaluation, not all training decisions',
        }

    def export_trace(self, path):
        target = Path(path)
        with target.open('w', newline='', encoding='utf-8') as fh:
            columns = ['policy_decision','flag_missing','true_index_1','policy_index_1','true_index_2','policy_index_2']
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.trace)
