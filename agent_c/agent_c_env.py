"""Agent C training environment with Agent B scenario sampling."""

import numpy as np

from agent_b.agent_b_env import AgentBMetaDriveEnv


class AgentCTrainingEnv(AgentBMetaDriveEnv):
    """
    Preserve frozen Agent B's training-scenario sampling.

    Environment physics, observations, rewards, and termination
    behavior are inherited from AgentBMetaDriveEnv.
    """

    def __init__(self, config, training_seed):
        self.training_seed = int(training_seed)
        self._training_scenario_rng = np.random.RandomState(
            self.training_seed
        )
        self.last_scenario_seed = None
        super().__init__(config)

    def reset(self, seed=None):
        if seed is None:
            seed = int(
                self._training_scenario_rng.randint(
                    self.start_index,
                    self.start_index + self.num_scenarios,
                )
            )

        self.last_scenario_seed = int(seed)
        return super().reset(seed=seed)
