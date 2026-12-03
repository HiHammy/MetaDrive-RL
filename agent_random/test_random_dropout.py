"""Fast, deterministic wrapper checks. Does NOT start MetaDrive or train."""
import numpy as np
import gymnasium as gym
from agent_b.lane_state_dropout import LaneStateBurstDropout
from agent_random.random_dropout import UniformOutageDropout


class Dummy(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(low=0., high=1., shape=(275,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1., high=1., shape=(2,), dtype=np.float32)
        self.step_no = 0

    def reset(self, *, seed=None, options=None):
        self.step_no = 0
        return np.full(275, .75, dtype=np.float32), {}

    def step(self, action):
        self.step_no += 1
        done = self.step_no == 23
        return np.full(275, .75, dtype=np.float32), 0., done, False, {}


def trajectory(randomize):
    cls = UniformOutageDropout if randomize else LaneStateBurstDropout
    kwargs = dict(target_fraction=.30, burst_length=3, rng_seed=1_000_033)
    if randomize:
        kwargs["replacement_rng_seed"] = 6_700_033
    else:
        kwargs["mask_value"] = .5
    w = cls(Dummy(), **kwargs)
    sequence = []
    burst_ids = []
    for _ in range(16):
        prior = w.masked_decisions
        obs, _ = w.reset()
        sequence.append((int(w.masked_decisions > prior), tuple(obs[[1, 2]])))
        burst_ids.append(w.bursts_started)
        while True:
            prior = w.masked_decisions
            obs, _, terminated, truncated, _ = w.step(np.array([0., 0.]))
            if terminated or truncated:
                break
            sequence.append((int(w.masked_decisions > prior), tuple(obs[[1, 2]])))
            burst_ids.append(w.bursts_started)
    return sequence, burst_ids, w.statistics()


def main():
    fixed, _, fixed_stats = trajectory(False)
    random, ids, random_stats = trajectory(True)
    assert [x[0] for x in fixed] == [x[0] for x in random], "Dropout timing changed!"
    assert len(fixed) == len(random) == 16 * 23
    values_by_burst = {}
    for (masked, pair), bid in zip(random, ids):
        assert all(0. <= v <= 1. for v in pair)
        if masked:
            assert pair != (.5, .5), "Fixed replacement leaked into randomized policy input"
            if bid in values_by_burst:
                assert pair == values_by_burst[bid], "Replacement changed within an outage"
            else:
                values_by_burst[bid] = pair
        else:
            assert pair == (np.float32(.75), np.float32(.75)), "Unmasked values changed"
    assert random_stats["replacement_draws"] == random_stats["bursts_started"]
    assert random_stats["actual_masked_decisions"] == fixed_stats["actual_masked_decisions"]
    random_again, _, _ = trajectory(True)
    assert random == random_again, "Independent random replacement is not reproducible"
    print("WRAPPER TEST PASS | identical dropout timing | one pair per burst | "
          "unmasked inputs unchanged | independent repeatable RNG | "
          f"masked_fraction={random_stats['actual_masked_fraction']:.3f} | "
          f"bursts={random_stats['bursts_started']}", flush=True)


if __name__ == "__main__":
    main()
