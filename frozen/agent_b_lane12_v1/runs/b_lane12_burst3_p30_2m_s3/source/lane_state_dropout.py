"""Paired lane-state observation outages for the refined Agent B experiment.

The wrapper masks observation indices 1 and 2 together while leaving every
other policy-visible value unchanged. Dropout uses a separate NumPy RNG so it
does not consume PPO or MetaDrive scenario randomness.
"""

import gymnasium as gym
import numpy as np


class LaneStateBurstDropout(gym.Wrapper):
    """Replace observation indices 1 and 2 during short paired outages.

    target_fraction is the approximate fraction of policy decisions masked,
    not the probability of starting an outage on every step. Terminal
    observations are not masked because the policy never acts on them. Reset
    ends any active burst but does not reseed the dropout generator.
    """

    MASK_INDICES = (1, 2)

    def __init__(
        self,
        env,
        *,
        target_fraction: float,
        burst_length: int,
        rng_seed: int,
        mask_value: float = 0.5,
    ):
        super().__init__(env)

        if not 0.0 <= target_fraction <= 1.0:
            raise ValueError("target_fraction must be in [0, 1]")
        if burst_length < 1:
            raise ValueError("burst_length must be >= 1")
        if rng_seed < 0:
            raise ValueError("rng_seed must be nonnegative")
        if not np.isfinite(mask_value):
            raise ValueError("mask_value must be finite")
        if tuple(self.observation_space.shape) != (275,):
            raise ValueError(f"Unexpected observation space: {self.observation_space}")

        self.target_fraction = float(target_fraction)
        self.burst_length = int(burst_length)
        self.rng_seed = int(rng_seed)
        self.mask_value = float(mask_value)
        self.rng = np.random.default_rng(self.rng_seed)
        self.remaining_in_burst = 0

        # For full-length bursts on an uninterrupted stream:
        # q = L*p / (1 + (L-1)*p). Solve for p.
        self.start_probability = (
            self.target_fraction
            / (
                self.burst_length
                - (self.burst_length - 1) * self.target_fraction
            )
            if self.target_fraction
            else 0.0
        )

        self.policy_decisions = 0
        self.masked_decisions = 0
        self.bursts_started = 0

        # Keep the declared observation space truthful even if a diagnostic
        # later uses a replacement value outside MetaDrive's normal bounds.
        low = np.array(self.observation_space.low, copy=True)
        high = np.array(self.observation_space.high, copy=True)
        for index in self.MASK_INDICES:
            low[index] = min(float(low[index]), self.mask_value)
            high[index] = max(float(high[index]), self.mask_value)
        self.observation_space = gym.spaces.Box(
            low=low,
            high=high,
            dtype=self.observation_space.dtype,
        )

    def _mask_policy_observation(self, observation):
        obs = np.asarray(observation)
        if obs.shape != (275,):
            raise ValueError(f"Expected (275,) observation, got {obs.shape}")

        self.policy_decisions += 1
        masking = False

        if self.remaining_in_burst > 0:
            self.remaining_in_burst -= 1
            masking = True
        elif self.start_probability == 1.0 or (
            self.start_probability > 0.0
            and self.rng.random() < self.start_probability
        ):
            self.remaining_in_burst = self.burst_length - 1
            self.bursts_started += 1
            masking = True

        if not masking:
            return observation

        masked = np.array(obs, copy=True)
        masked[list(self.MASK_INDICES)] = self.mask_value
        self.masked_decisions += 1
        return masked

    def reset(self, **kwargs):
        # Do not allow one outage to span two different episodes.
        self.remaining_in_burst = 0
        observation, info = self.env.reset(**kwargs)
        return self._mask_policy_observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        # No policy action is chosen from a terminal observation.
        if not (terminated or truncated):
            observation = self._mask_policy_observation(observation)

        return observation, reward, terminated, truncated, info

    def statistics(self):
        n = self.policy_decisions
        return {
            "actual_policy_decisions": n,
            "actual_masked_decisions": self.masked_decisions,
            "actual_masked_fraction": self.masked_decisions / n if n else 0.0,
            "bursts_started": self.bursts_started,
            "start_probability_when_eligible": self.start_probability,
        }
