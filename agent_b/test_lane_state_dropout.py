"""No-MetaDrive preflight for finalized paired lane-state dropout."""

import gymnasium as gym
import numpy as np

from lane_state_dropout import LaneStateBurstDropout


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
    env = LaneStateBurstDropout(
        FakeEnv(),
        target_fraction=fraction,
        burst_length=burst_length,
        rng_seed=seed,
        mask_value=0.5,
    )

    obs, _ = env.reset()
    flags = []
    keep = np.ones(275, dtype=bool)
    keep[[1, 2]] = False

    for t in range(decisions):
        assert obs.shape == (275,)
        assert obs.dtype == np.float32
        assert np.array_equal(obs[keep], env.env.clean[keep]), "Non-target feature changed"

        missing_1 = obs[1] == 0.5
        missing_2 = obs[2] == 0.5
        assert missing_1 == missing_2, "Indices 1 and 2 were not masked together"

        missing = bool(missing_1 and missing_2)
        if not missing:
            assert obs[1] == env.env.clean[1]
            assert obs[2] == env.env.clean[2]

        assert env.observation_space.contains(obs)
        flags.append(missing)

        if t < decisions - 1:
            obs, _, terminated, truncated, _ = env.step(
                np.zeros(2, dtype=np.float32)
            )
            if terminated or truncated:
                obs, _ = env.reset()

    stats = env.statistics()
    env.close()

    assert stats["actual_policy_decisions"] == decisions
    assert stats["actual_masked_decisions"] == sum(flags)
    return flags, stats


def main():
    clean, clean_stats = observed_sequence(0.0, 3, 123, 100)
    assert sum(clean) == 0
    assert clean_stats["actual_masked_decisions"] == 0

    full, full_stats = observed_sequence(1.0, 3, 123, 100)
    assert all(full)
    assert full_stats["actual_masked_decisions"] == 100

    a, stats = observed_sequence(0.30, 3, 123, 10_000)
    b, _ = observed_sequence(0.30, 3, 123, 10_000)
    assert a == b, "Seeded dropout schedule is not repeatable"
    assert 0.26 < stats["actual_masked_fraction"] < 0.34, stats

    print("PASS: finalized paired lane-state dropout preflight")
    print("      masked indices = [1, 2]")
    print("      mask value = 0.5")
    print("      burst length = 3 decisions")
    print("      all other 273 values remain unchanged")
    print("      zero/full dropout behavior correct")
    print("      seeded RNG is repeatable")
    print("      reset/terminal handling works")
    print(
        f"      approximate 30% target: "
        f"observed {stats['actual_masked_fraction']:.2%}"
    )


if __name__ == "__main__":
    main()
