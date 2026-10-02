"""Quick no-MetaDrive preflight for Agent B LiDAR burst masking."""
import numpy as np
import gymnasium as gym
from sensor_dropout import LidarBurstDropout


class FakeEnv(gym.Env):
    observation_space = gym.spaces.Box(0.0, 1.0, shape=(275,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def __init__(self):
        super().__init__()
        self.n = 0
        self.clean = np.linspace(0.1, 0.9, 275, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.n = 0
        return self.clean.copy(), {}

    def step(self, action):
        self.n += 1
        return self.clean.copy(), 0.5, self.n == 50, False, {}


def observed_sequence(fraction, burst_length, seed, decisions):
    env = LidarBurstDropout(FakeEnv(), target_fraction=fraction,
                            burst_length=burst_length, rng_seed=seed)
    obs, _ = env.reset()
    flags = []
    for t in range(decisions):
        assert obs.shape == (275,) and obs.dtype == np.float32
        assert np.array_equal(obs[:35], env.env.clean[:35]), "Non-LiDAR features changed"
        missing = np.all(obs[35:275] == 0.0)
        assert missing or np.array_equal(obs[35:275], env.env.clean[35:275]), "Partial LiDAR mask"
        flags.append(bool(missing))
        if t < decisions - 1:
            obs, _, term, trunc, _ = env.step(np.zeros(2, dtype=np.float32))
            if term or trunc:
                obs, _ = env.reset()
    stats = env.statistics()
    env.close()
    assert stats["actual_policy_decisions"] == decisions
    assert stats["actual_masked_decisions"] == sum(flags)
    return flags, stats


def main():
    clean, c = observed_sequence(0.0, 3, 123, 100)
    assert sum(clean) == 0
    full, f = observed_sequence(1.0, 3, 123, 100)
    assert all(full)
    a, stats = observed_sequence(0.2, 3, 123, 10_000)
    b, _ = observed_sequence(0.2, 3, 123, 10_000)
    assert a == b, "Independent seeded dropout is not repeatable"
    assert 0.16 < stats["actual_masked_fraction"] < 0.24, stats
    print("PASS: zero dropout, full dropout, exact LiDAR-only masking,")
    print("      float32/275 shape, separate seeded RNG, terminal handling,")
    print(f"      approximate 20% target: observed {stats['actual_masked_fraction']:.2%}")


if __name__ == "__main__":
    main()
