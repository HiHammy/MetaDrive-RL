"""Agent C configuration anchored to the frozen Agent B experiment."""

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
RESULTS = PROJECT_ROOT / "results" / "agent_c"

FROZEN_B_RUNS = (
    PROJECT_ROOT / "frozen" / "agent_b_lane12_v1" / "runs"
)

TRAINING_SEEDS = tuple(range(5))


def load_b_run(seed):
    path = (
        FROZEN_B_RUNS
        / f"b_lane12_burst3_p30_2m_s{seed}"
        / "run.json"
    )
    with path.open(encoding="utf-8") as f:
        return json.load(f)


reference = load_b_run(0)

# Verify every frozen B training seed used the same recipe.
for seed in TRAINING_SEEDS:
    run = load_b_run(seed)

    if run["status"] != "complete" or run["seed"] != seed:
        raise RuntimeError(f"Invalid frozen B run: seed {seed}")

    for key in ("env_overrides", "splits", "ppo"):
        if run[key] != reference[key]:
            raise RuntimeError(
                f"Frozen B configuration mismatch: seed {seed}, {key}"
            )

    dropout = run["lane_state_dropout"]

    if (
        dropout["masked_indices"] != [1, 2]
        or dropout["mask_value"] != 0.5
        or dropout["target_decision_fraction"] != 0.30
        or dropout["burst_length_decisions"] != 3
        or dropout["independent_rng_seed"] != 1000033 + seed
    ):
        raise RuntimeError(
            f"Frozen B dropout mismatch: seed {seed}"
        )

    if run["actual_steps"] != reference["actual_steps"]:
        raise RuntimeError(
            f"Frozen B training budget mismatch: seed {seed}"
        )


ENV_CONFIG = deepcopy(reference["env_overrides"])
SPLITS = deepcopy(reference["splits"])
B_PPO_REFERENCE = deepcopy(reference["ppo"])

LANE_DROPOUT_FRACTION = 0.30
LANE_DROPOUT_BURST = 3
LANE_MASK_VALUE = 0.5

REQUESTED_STEPS = reference["requested_steps"]
REFERENCE_ACTUAL_STEPS = reference["actual_steps"]

ALGORITHM = "RecurrentPPO"
POLICY = "MlpLstmPolicy"


def environment_config(split):
    config = deepcopy(ENV_CONFIG)
    start, count = SPLITS[split]
    config.update(start_seed=start, num_scenarios=count)
    return config
