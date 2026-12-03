"""Uniform(0,1) replacement, drawn ONCE per 3-decision lane-state outage.

Preserve the frozen LaneStateBurstDropout's decision/outage schedule exactly.
Use an independent RNG for replacement so sampling replacement values cannot
change which timesteps are masked, or consume PPO / MetaDrive randomness.
"""

import gymnasium as gym
import numpy as np
from agent_b.lane_state_dropout import LaneStateBurstDropout


class UniformOutageDropout(LaneStateBurstDropout):
    def __init__(self, env, *, target_fraction=0.30, burst_length=3,
                 rng_seed=1_000_033, replacement_rng_seed=6_700_033):
        super().__init__(env, target_fraction=target_fraction,
                         burst_length=burst_length, rng_seed=rng_seed,
                         mask_value=0.5)
        if replacement_rng_seed < 0:
            raise ValueError("replacement_rng_seed must be nonnegative")
        self.replacement_rng_seed = int(replacement_rng_seed)
        self.replacement_rng = np.random.default_rng(self.replacement_rng_seed)
        self.current_pair = None
        self.last_drawn_burst_id = -1
        self.replacement_draws = 0

        # Include all possible U[0,1) replacements in advertised bounds.
        low = np.array(self.observation_space.low, copy=True)
        high = np.array(self.observation_space.high, copy=True)
        low[[1, 2]] = np.minimum(low[[1, 2]], 0.0)
        high[[1, 2]] = np.maximum(high[[1, 2]], 1.0)
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.observation_space.dtype)

    def _mask_policy_observation(self, observation):
        before = self.masked_decisions
        # Original implementation decides WHEN to mask, with its own RNG.
        result = super()._mask_policy_observation(observation)
        if self.masked_decisions == before:
            return result

        # A new burst has started, even if it touches the prior burst with
        # no unmasked decision in between. Sample independently once/burst.
        if self.last_drawn_burst_id != self.bursts_started:
            self.current_pair = self.replacement_rng.uniform(0.0, 1.0, size=2)
            self.last_drawn_burst_id = self.bursts_started
            self.replacement_draws += 1

        result = np.array(result, copy=True)
        result[[1, 2]] = self.current_pair
        return result

    def statistics(self):
        details = super().statistics()
        details.update({
            "replacement": "uniform_0_1_per_outage",
            "replacement_rng_seed": self.replacement_rng_seed,
            "replacement_draws": self.replacement_draws,
        })
        return details
