"""Refined Agent B PPO: frozen A recipe with paired lane-state observation outages."""

import argparse
from copy import deepcopy
import shutil
import subprocess
import time
from pathlib import Path


import numpy as np
#from metadrive import MetaDriveEnv
from agent_b_env import AgentBMetaDriveEnv
from smooth_reward import smooth_reward_components
from weekend_flag.lane_state_with_flag import LaneStateBurstWithFlag
from agent_b_config import (
    ROOT,
    SPLITS,
    ENV_CONFIG,
    PPO_CONFIG,
    environment_config,
    run_path,
    versions,
    write_json,
    validate_spaces,
)


def _validate_flag_spaces(env):
    if env.observation_space.shape != (276,) or env.action_space.shape != (2,):
        raise RuntimeError(f'Flag-model observation/action dimensions incorrect: {env.observation_space}, {env.action_space}')


def _require_frozen_a_recipe():
    """Fail closed if the shared Agent B config drifts from frozen Agent A."""
    expected_env = {
        "map": 3,
        "traffic_density": 0.10,
        "horizon": 1000,
        "decision_repeat": 5,
        "physics_world_step_size": 0.02,
        "driving_reward": 1.0,
        "speed_reward": 0.1,
        "success_reward": 100.0,
        "out_of_road_penalty": 5.0,
        "crash_vehicle_penalty": 5.0,
        "crash_object_penalty": 5.0,
        "use_lateral_reward": True,
        "out_of_road_done": True,
        "on_continuous_line_done": False,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "truncate_as_terminate": False,
    }
    for key, expected in expected_env.items():
        if ENV_CONFIG.get(key) != expected:
            raise RuntimeError(
                f"Controlled recipe mismatch: ENV_CONFIG[{key!r}] = "
                f"{ENV_CONFIG.get(key)!r}, expected {expected!r}."
            )

    speed = ENV_CONFIG.get("agent_configs", {}).get("default_agent", {}).get(
        "max_speed_km_h"
    )
    if float(speed) != 30.0:
        raise RuntimeError(
            f"Controlled recipe mismatch: max_speed_km_h={speed!r}, expected 30."
        )

    expected_splits = {
        "train": [0, 500],
        "validation": [1000, 50],
        "test_reserved": [2000, 100],
    }
    if {k: list(v) for k, v in SPLITS.items()} != expected_splits:
        raise RuntimeError(
            f"Controlled recipe mismatch: SPLITS={SPLITS!r}, expected {expected_splits!r}."
        )

    for sensor_name in ("lidar", "side_detector", "lane_line_detector"):
        prob = ENV_CONFIG.get("vehicle_config", {}).get(sensor_name, {}).get(
            "dropout_prob"
        )
        if float(prob) != 0.0:
            raise RuntimeError(
                f"Simulator-native {sensor_name} dropout must remain 0.0, got {prob!r}."
            )

    expected_ppo = {
        "learning_rate": 0.0003,
        "n_steps": 20480,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "normalize_advantage": True,
    }
    for key, expected in expected_ppo.items():
        if PPO_CONFIG.get(key) != expected:
            raise RuntimeError(
                f"Controlled recipe mismatch: PPO_CONFIG[{key!r}] = "
                f"{PPO_CONFIG.get(key)!r}, expected {expected!r}."
            )

    arch = PPO_CONFIG.get("policy_kwargs", {}).get("net_arch", {})
    if arch != {"pi": [64, 64], "vf": [64, 64]}:
        raise RuntimeError(
            f"Controlled recipe mismatch: policy net_arch={arch!r}, expected 64x64/64x64."
        )


#class ReproducibleMetaDriveEnv(MetaDriveEnv):
class ReproducibleMetaDriveEnv(AgentBMetaDriveEnv):
    """
    MetaDrive environment with deterministic training-scenario sampling.

    In controlled Agent B runs all optional shaping weights are zero.
    Internal risk diagnostics (inherited from Agent A) inspect raw observations,
    not the dropout-masked policy input; they must not be used as B policy features.

    Optional smooth-driving reward shaping uses training-time simulator
    navigation/reference-lane geometry. It changes only the reward and does
    not add information to the policy observation.
    """

    STATE_NAV_FEATURES = 19
    VEHICLE_FEATURES_PER_SLOT = 4

    def __init__(
        self,
        config,
        training_seed,
        traffic_risk_weight=0.0,
        traffic_risk_horizon_s=3.0,
        traffic_risk_distance_m=5.0,
        ttc_risk_weight=0.0,
        ttc_risk_horizon_s=3.0,
        ttc_collision_radius_m=3.0,
        smooth_lane_weight=0.0,
        smooth_heading_weight=0.0,
        smooth_heading_scale_deg=15.0,
    ):
        self._training_scenario_rng = np.random.RandomState(training_seed)

        self._traffic_risk_weight = float(traffic_risk_weight)
        self._traffic_risk_horizon_s = float(traffic_risk_horizon_s)
        self._traffic_risk_distance_m = float(traffic_risk_distance_m)

        self._ttc_risk_weight = float(ttc_risk_weight)
        self._ttc_risk_horizon_s = float(ttc_risk_horizon_s)
        self._ttc_collision_radius_m = float(ttc_collision_radius_m)

        self._smooth_lane_weight = float(smooth_lane_weight)
        self._smooth_heading_weight = float(smooth_heading_weight)
        self._smooth_heading_scale_deg = float(smooth_heading_scale_deg)

        self._last_policy_observation = None
        self._last_traffic_risk = 0.0
        self._last_ttc_risk = 0.0

        super().__init__(config)

    def reset(self, seed=None):
        if seed is None:
            seed = int(
                self._training_scenario_rng.randint(
                    self.start_index,
                    self.start_index + self.num_scenarios,
                )
            )

        observation, info = super().reset(seed=seed)

        self._last_policy_observation = np.asarray(
            observation,
            dtype=np.float64,
        ).copy()

        self._last_traffic_risk = self._traffic_risk_from_observation(
            self._last_policy_observation
        )
        self._last_ttc_risk = self._ttc_risk_from_observation(
            self._last_policy_observation
        )

        return observation, info

    def _traffic_risk_from_observation(self, observation):
        """
        Return a scalar risk in [0, 1] using only the four policy-visible
        nearby-vehicle entries.

        Each nearby-vehicle slot contains:
            [relative_forward_position,
             relative_lateral_position,
             relative_forward_velocity,
             relative_lateral_velocity]

        MetaDrive normalizes both position and velocity to [0, 1].
        We decode those values using the same lidar distance and agent
        max-speed scales that MetaDrive uses.

        For each present vehicle, assume constant relative velocity and
        compute the predicted time and distance of closest approach (CPA).
        Risk is nonzero only when:
          - closest approach is in the future,
          - it occurs within traffic_risk_horizon_s,
          - the predicted center-to-center distance is below
            traffic_risk_distance_m.

        The maximum risk across the visible vehicle slots is used so the
        shaping term does not grow simply because traffic density is higher.
        """
        if self._traffic_risk_weight <= 0.0:
            return 0.0

        obs = np.asarray(
            observation,
            dtype=np.float64,
        ).reshape(-1)

        vehicle = self.agent

        num_others = int(
            vehicle.config["lidar"]["num_others"]
        )
        num_lasers = int(
            vehicle.config["lidar"]["num_lasers"]
        )
        lidar_distance_m = float(
            vehicle.config["lidar"]["distance"]
        )
        max_speed_kmh = float(
            vehicle.max_speed_km_h
        )

        expected_size = (
            self.STATE_NAV_FEATURES
            + num_others * self.VEHICLE_FEATURES_PER_SLOT
            + num_lasers
        )

        if obs.size != expected_size:
            raise RuntimeError(
                "Traffic-risk reward expected observation size "
                f"{expected_size}, got {obs.size}. "
                "Refusing to guess a different observation layout."
            )

        risk = 0.0

        start = self.STATE_NAV_FEATURES

        for slot_index in range(num_others):
            slot_start = (
                start
                + slot_index * self.VEHICLE_FEATURES_PER_SLOT
            )
            slot = obs[
                slot_start:
                slot_start + self.VEHICLE_FEATURES_PER_SLOT
            ]

            # MetaDrive zero-pads unused nearby-vehicle slots.
            if np.all(slot == 0.0):
                continue

            position_m = (
                (2.0 * slot[:2] - 1.0)
                * lidar_distance_m
            )

            relative_velocity_mps = (
                (2.0 * slot[2:] - 1.0)
                * max_speed_kmh
                / 3.6
            )

            # Ignore vehicles whose centers are already clearly behind the
            # ego vehicle. This first experiment targets forward/crossing
            # collision risk rather than rear-approach behavior.
            if position_m[0] < 0.0:
                continue

            velocity_sq = float(
                np.dot(
                    relative_velocity_mps,
                    relative_velocity_mps,
                )
            )

            if velocity_sq <= 1e-12:
                continue

            time_to_cpa_s = float(
                -np.dot(
                    position_m,
                    relative_velocity_mps,
                )
                / velocity_sq
            )

            if (
                time_to_cpa_s <= 0.0
                or time_to_cpa_s
                > self._traffic_risk_horizon_s
            ):
                continue

            cpa_position_m = (
                position_m
                + relative_velocity_mps * time_to_cpa_s
            )

            cpa_distance_m = float(
                np.linalg.norm(cpa_position_m)
            )

            if cpa_distance_m >= self._traffic_risk_distance_m:
                continue

            time_factor = (
                1.0
                - time_to_cpa_s
                / self._traffic_risk_horizon_s
            )

            distance_factor = (
                1.0
                - cpa_distance_m
                / self._traffic_risk_distance_m
            )

            vehicle_risk = float(
                np.clip(
                    time_factor * distance_factor,
                    0.0,
                    1.0,
                )
            )

            risk = max(risk, vehicle_risk)

        return float(risk)

    def _ttc_risk_from_observation(self, observation):
        """
        Return a scalar TTC risk in [0, 1] from policy-visible vehicle slots.

        This experiment uses a constant-relative-velocity collision-circle
        model. For each visible vehicle, solve for the earliest future time
        at which the relative center-to-center distance reaches the configured
        collision radius. If no future contact is predicted within the TTC
        horizon, risk is zero. Otherwise:

            risk = 1 - TTC / horizon

        The maximum risk across visible forward/crossing vehicles is used.
        No simulator object IDs or privileged ground-truth vehicle states are
        used.
        """
        if self._ttc_risk_weight <= 0.0:
            return 0.0

        obs = np.asarray(
            observation,
            dtype=np.float64,
        ).reshape(-1)

        vehicle = self.agent

        num_others = int(
            vehicle.config["lidar"]["num_others"]
        )
        num_lasers = int(
            vehicle.config["lidar"]["num_lasers"]
        )
        lidar_distance_m = float(
            vehicle.config["lidar"]["distance"]
        )
        max_speed_kmh = float(
            vehicle.max_speed_km_h
        )

        expected_size = (
            self.STATE_NAV_FEATURES
            + num_others * self.VEHICLE_FEATURES_PER_SLOT
            + num_lasers
        )

        if obs.size != expected_size:
            raise RuntimeError(
                "TTC reward expected observation size "
                f"{expected_size}, got {obs.size}. "
                "Refusing to guess a different observation layout."
            )

        risk = 0.0
        start = self.STATE_NAV_FEATURES
        radius_sq = self._ttc_collision_radius_m ** 2

        for slot_index in range(num_others):
            slot_start = (
                start
                + slot_index * self.VEHICLE_FEATURES_PER_SLOT
            )
            slot = obs[
                slot_start:
                slot_start + self.VEHICLE_FEATURES_PER_SLOT
            ]

            if np.all(slot == 0.0):
                continue

            position_m = (
                (2.0 * slot[:2] - 1.0)
                * lidar_distance_m
            )

            relative_velocity_mps = (
                (2.0 * slot[2:] - 1.0)
                * max_speed_kmh
                / 3.6
            )

            # Keep this focused on forward/crossing conflicts, matching the
            # collision behavior we diagnosed.
            if position_m[0] < 0.0:
                continue

            a = float(
                np.dot(
                    relative_velocity_mps,
                    relative_velocity_mps,
                )
            )

            if a <= 1e-12:
                continue

            b = 2.0 * float(
                np.dot(
                    position_m,
                    relative_velocity_mps,
                )
            )
            c = float(
                np.dot(position_m, position_m)
                - radius_sq
            )

            # Already inside the configured collision circle.
            if c <= 0.0:
                time_to_collision_s = 0.0
            else:
                discriminant = b * b - 4.0 * a * c

                if discriminant < 0.0:
                    continue

                sqrt_discriminant = float(
                    np.sqrt(discriminant)
                )

                t1 = (
                    -b - sqrt_discriminant
                ) / (2.0 * a)
                t2 = (
                    -b + sqrt_discriminant
                ) / (2.0 * a)

                positive_roots = [
                    t
                    for t in (t1, t2)
                    if t >= 0.0
                ]

                if not positive_roots:
                    continue

                time_to_collision_s = min(positive_roots)

            if time_to_collision_s > self._ttc_risk_horizon_s:
                continue

            vehicle_risk = float(
                np.clip(
                    1.0
                    - time_to_collision_s
                    / self._ttc_risk_horizon_s,
                    0.0,
                    1.0,
                )
            )

            risk = max(risk, vehicle_risk)

        return float(risk)

    def step(self, action):
        # The stored observation is exactly the observation on which PPO
        # selected this action. Compute risk BEFORE advancing the simulator.
        pre_action_risk = float(
            self._last_traffic_risk
        )
        pre_action_ttc_risk = float(
            self._last_ttc_risk
        )

        pre_action_smooth = smooth_reward_components(
            self.agent,
            lane_weight=self._smooth_lane_weight,
            heading_weight=self._smooth_heading_weight,
            heading_scale_deg=self._smooth_heading_scale_deg,
        )

        observation, reward, terminated, truncated, info = super().step(
            action
        )

        risk_penalty = (
            self._traffic_risk_weight
            * pre_action_risk
        )

        reward_after_traffic_risk = (
            float(reward) - risk_penalty
        )

        ttc_penalty = (
            self._ttc_risk_weight
            * pre_action_ttc_risk
        )

        reward_after_ttc = (
            reward_after_traffic_risk
            - ttc_penalty
        )

        smooth_penalty = float(
            pre_action_smooth["total_penalty"]
        )

        shaped_reward = (
            reward_after_ttc
            - smooth_penalty
        )

        # Diagnostic fields only. They do not enter the policy observation.
        info = dict(info)
        info["base_reward_before_traffic_risk"] = float(reward)
        info["traffic_risk"] = pre_action_risk
        info["traffic_risk_penalty"] = risk_penalty
        info["reward_after_traffic_risk"] = reward_after_traffic_risk

        info["ttc_risk"] = pre_action_ttc_risk
        info["ttc_risk_penalty"] = ttc_penalty
        info["reward_after_ttc"] = reward_after_ttc

        info["smooth_reward_valid"] = bool(
            pre_action_smooth["valid"]
        )
        info["smooth_lane_component"] = float(
            pre_action_smooth["lane_component"]
        )
        info["smooth_heading_component"] = float(
            pre_action_smooth["heading_component"]
        )
        info["smooth_lane_penalty"] = float(
            pre_action_smooth["lane_penalty"]
        )
        info["smooth_heading_penalty"] = float(
            pre_action_smooth["heading_penalty"]
        )
        info["smooth_reward_penalty"] = smooth_penalty
        info["reward_after_all_shaping"] = shaped_reward

        self._last_policy_observation = np.asarray(
            observation,
            dtype=np.float64,
        ).copy()

        if terminated or truncated:
            self._last_traffic_risk = 0.0
            self._last_ttc_risk = 0.0
        else:
            self._last_traffic_risk = self._traffic_risk_from_observation(
                self._last_policy_observation
            )
            self._last_ttc_risk = self._ttc_risk_from_observation(
                self._last_policy_observation
            )

        return (
            observation,
            shaped_reward,
            terminated,
            truncated,
            info,
        )


def main():
    parser = argparse.ArgumentParser()

    # ------------------------------------------------------------------
    # BASIC RUN SETTINGS
    # ------------------------------------------------------------------
    parser.add_argument("--run", required=True)

    parser.add_argument(
        "--steps",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PPO training seed, not a map seed.",
    )

    # ------------------------------------------------------------------
    # SCENARIO SPLITS
    # ------------------------------------------------------------------
    parser.add_argument(
        "--train-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional training split override: START COUNT.",
    )

    parser.add_argument(
        "--validation-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional validation split override: START COUNT.",
    )

    parser.add_argument(
        "--test-split",
        type=int,
        nargs=2,
        metavar=("START", "COUNT"),
        default=None,
        help="Optional reserved-test split override: START COUNT.",
    )

    # ------------------------------------------------------------------
    # MAX VEHICLE SPEED
    # ------------------------------------------------------------------
    parser.add_argument(
        "--max-speed-kmh",
        type=float,
        default=None,
        help="Optional override for the default agent maximum speed in km/h.",
    )

    # ------------------------------------------------------------------
    # OPTIONAL TRAFFIC-RISK REWARD SHAPING
    # ------------------------------------------------------------------
    parser.add_argument(
        "--traffic-risk-weight",
        type=float,
        default=0.0,
        help=(
            "Optional dense traffic-risk penalty weight. "
            "0.0 preserves the original reward exactly."
        ),
    )

    parser.add_argument(
        "--traffic-risk-horizon-s",
        type=float,
        default=3.0,
        help=(
            "Future closest-approach horizon in seconds for the "
            "traffic-risk reward."
        ),
    )

    parser.add_argument(
        "--traffic-risk-distance-m",
        type=float,
        default=5.0,
        help=(
            "Predicted closest-approach distance below which "
            "traffic risk becomes nonzero."
        ),
    )

    # ------------------------------------------------------------------
    # OPTIONAL TTC REWARD SHAPING
    # ------------------------------------------------------------------
    parser.add_argument(
        "--ttc-risk-weight",
        type=float,
        default=0.0,
        help=(
            "Optional policy-visible TTC collision-risk penalty weight. "
            "0.0 disables TTC shaping."
        ),
    )

    parser.add_argument(
        "--ttc-risk-horizon-s",
        type=float,
        default=3.0,
        help="Future TTC horizon in seconds.",
    )

    parser.add_argument(
        "--ttc-collision-radius-m",
        type=float,
        default=3.0,
        help=(
            "Center-to-center collision-circle radius in meters "
            "for the TTC model."
        ),
    )

    # ------------------------------------------------------------------
    # OPTIONAL SMOOTH-DRIVING REWARD SHAPING
    # ------------------------------------------------------------------
    parser.add_argument(
        "--smooth-lane-weight",
        type=float,
        default=0.0,
        help=(
            "Lane-centering penalty weight. "
            "0.0 disables lane-center shaping."
        ),
    )

    parser.add_argument(
        "--smooth-heading-weight",
        type=float,
        default=0.0,
        help=(
            "Heading-alignment penalty weight. "
            "0.0 disables heading shaping."
        ),
    )

    parser.add_argument(
        "--smooth-heading-scale-deg",
        type=float,
        default=15.0,
        help=(
            "Heading error in degrees corresponding to "
            "a normalized heading component of 1.0."
        ),
    )

    # ------------------------------------------------------------------
    # LEARNING RATE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optional override for PPO learning rate.",
    )

    # ------------------------------------------------------------------
    # N_STEPS
    # ------------------------------------------------------------------
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help="Optional override for PPO rollout length.",
    )

    # ------------------------------------------------------------------
    # NETWORK SIZE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--net-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for both actor and critic.",
    )

    # ------------------------------------------------------------------
    # ACTOR / CRITIC SIZE
    # ------------------------------------------------------------------
    parser.add_argument(
        "--actor-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for the actor only.",
    )

    parser.add_argument(
        "--critic-size",
        type=int,
        default=None,
        help="Optional hidden-layer size for the critic only.",
    )

    # ------------------------------------------------------------------
    # INITIAL ACTION STANDARD DEVIATION
    # ------------------------------------------------------------------
    parser.add_argument(
        "--log-std-init",
        type=float,
        default=None,
        help="Optional initial log standard deviation for continuous actions.",
    )

    # ------------------------------------------------------------------
    # gSDE EXPLORATION
    # ------------------------------------------------------------------
    parser.add_argument(
        "--use-sde",
        action="store_true",
        help="Enable generalized State Dependent Exploration (gSDE).",
    )

    parser.add_argument(
        "--sde-sample-freq",
        type=int,
        default=None,
        help="How often to resample gSDE exploration noise.",
    )

    # Refined controlled Agent B condition: paired lane-state observation outages.
    # These values are intentionally locked so full runs cannot silently drift
    # from the predeclared experiment.
    parser.add_argument(
        "--lane-dropout-fraction", type=float, default=0.30,
        help="Locked controlled value: target masked-decision fraction (0.30).",
    )
    parser.add_argument(
        "--lane-dropout-burst", type=int, default=3,
        help="Locked controlled value: consecutive decisions per outage (3).",
    )
    parser.add_argument(
        "--lane-mask-value", type=float, default=0.5,
        help="Locked controlled value: replacement for indices 1 and 2 (0.5).",
    )
    parser.add_argument(
        "--dropout-seed", type=int, default=None,
        help="Independent dropout RNG seed (default 1000033 + PPO seed).",
    )

    args = parser.parse_args()
    if abs(args.lane_dropout_fraction - 0.30) > 1e-12:
        parser.error("Controlled refined Agent B requires --lane-dropout-fraction 0.30")
    if args.lane_dropout_burst != 3:
        parser.error("Controlled refined Agent B requires --lane-dropout-burst 3")
    if abs(args.lane_mask_value - 0.5) > 1e-12:
        parser.error("Controlled refined Agent B requires --lane-mask-value 0.5")
    if args.dropout_seed is not None and args.dropout_seed < 0:
        parser.error("dropout-seed must be nonnegative")
    # The controlled B/A study uses frozen A's reward, without optional shaping.
    if any((args.traffic_risk_weight, args.ttc_risk_weight,
            args.smooth_lane_weight, args.smooth_heading_weight)):
        parser.error("Controlled Agent B experiment requires all optional reward-shaping weights to be 0")

    if args.steps <= 0 or not 0 <= args.seed <= 4:
        parser.error("steps must be positive; controlled training seed must be one of 0,1,2,3,4")

    # Fail closed on accidental changes to the frozen Agent A recipe.
    _require_frozen_a_recipe()

    if args.train_split is not None and args.train_split != [0, 500]:
        parser.error("Controlled refined Agent B requires train split 0 500")
    if args.validation_split is not None and args.validation_split != [1000, 50]:
        parser.error("Controlled refined Agent B requires validation split 1000 50")
    if args.test_split is not None and args.test_split != [2000, 100]:
        parser.error("Controlled refined Agent B requires reserved-test split 2000 100")
    if args.max_speed_kmh is not None and abs(args.max_speed_kmh - 30.0) > 1e-12:
        parser.error("Controlled refined Agent B requires max speed 30 km/h")
    if args.learning_rate is not None and abs(args.learning_rate - 0.0003) > 1e-15:
        parser.error("Controlled refined Agent B requires learning rate 3e-4")
    if args.n_steps is not None and args.n_steps != 20_480:
        parser.error("Controlled refined Agent B requires n_steps=20480")
    if args.net_size is not None and args.net_size != 64:
        parser.error("Controlled refined Agent B requires --net-size 64 when specified")
    if args.actor_size is not None and args.actor_size != 64:
        parser.error("Controlled refined Agent B requires --actor-size 64 when specified")
    if args.critic_size is not None and args.critic_size != 64:
        parser.error("Controlled refined Agent B requires --critic-size 64 when specified")
    if args.log_std_init is not None:
        parser.error("Controlled refined Agent B does not permit a log-std override")
    if args.use_sde or args.sde_sample_freq is not None:
        parser.error("Controlled refined Agent B requires gSDE disabled")

    expected_dropout_seed = 1_000_033 + args.seed
    if args.dropout_seed is not None and args.dropout_seed != expected_dropout_seed:
        parser.error(
            f"Controlled refined Agent B requires dropout seed {expected_dropout_seed} "
            f"for PPO seed {args.seed}"
        )
    dropout_seed = expected_dropout_seed

    if args.traffic_risk_weight < 0:
        parser.error("traffic-risk-weight must be nonnegative")

    if args.traffic_risk_horizon_s <= 0:
        parser.error("traffic-risk-horizon-s must be positive")

    if args.traffic_risk_distance_m <= 0:
        parser.error("traffic-risk-distance-m must be positive")

    if args.ttc_risk_weight < 0:
        parser.error("ttc-risk-weight must be nonnegative")

    if args.ttc_risk_horizon_s <= 0:
        parser.error("ttc-risk-horizon-s must be positive")

    if args.ttc_collision_radius_m <= 0:
        parser.error("ttc-collision-radius-m must be positive")

    if args.smooth_lane_weight < 0:
        parser.error("smooth-lane-weight must be nonnegative")

    if args.smooth_heading_weight < 0:
        parser.error("smooth-heading-weight must be nonnegative")

    if args.smooth_heading_scale_deg <= 0:
        parser.error("smooth-heading-scale-deg must be positive")

    # ------------------------------------------------------------------
    # SCENARIO SPLITS
    # ------------------------------------------------------------------
    effective_splits = {
        name: list(values)
        for name, values in SPLITS.items()
    }

    split_overrides = {
        "train": args.train_split,
        "validation": args.validation_split,
        "test_reserved": args.test_split,
    }

    for split_name, override in split_overrides.items():
        if override is None:
            continue

        start, count = override

        if start < 0 or count <= 0:
            parser.error(
                f"{split_name} split START must be nonnegative "
                "and COUNT must be positive"
            )

        effective_splits[split_name] = [start, count]

    # Copy the baseline environment configuration so command-line experiments
    # do not modify the permanent configuration in agent_b_config.py.
    env_overrides = deepcopy(ENV_CONFIG)

    # ------------------------------------------------------------------
    # MAX VEHICLE SPEED
    # ------------------------------------------------------------------
    if args.max_speed_kmh is not None:
        if args.max_speed_kmh <= 0:
            parser.error("max-speed-kmh must be positive")

        try:
            env_overrides["agent_configs"]["default_agent"][
                "max_speed_km_h"
            ] = args.max_speed_kmh
        except KeyError as exc:
            raise RuntimeError(
                "Expected max speed at "
                "ENV_CONFIG['agent_configs']['default_agent']['max_speed_km_h']; "
                "refusing to guess a different configuration path."
            ) from exc

    # Copy the baseline PPO configuration so command-line experiments do not
    # modify the permanent configuration in agent_b_config.py.
    ppo_config = dict(PPO_CONFIG)

    # ------------------------------------------------------------------
    # LEARNING RATE
    # ------------------------------------------------------------------
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            parser.error("learning-rate must be positive")

        ppo_config["learning_rate"] = args.learning_rate

    # ------------------------------------------------------------------
    # N_STEPS
    # ------------------------------------------------------------------
    if args.n_steps is not None:
        if args.n_steps <= 1:
            parser.error("n-steps must be greater than 1")

        ppo_config["n_steps"] = args.n_steps

    # ------------------------------------------------------------------
    # NETWORK SIZE
    # ------------------------------------------------------------------
    if args.net_size is not None:
        if args.net_size <= 0:
            parser.error("net-size must be positive")

        # Copy policy_kwargs before modifying it so the baseline config
        # remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        policy_kwargs["net_arch"] = dict(
            pi=[args.net_size, args.net_size],
            vf=[args.net_size, args.net_size],
        )

        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # ACTOR / CRITIC SIZE
    # ------------------------------------------------------------------
    if args.actor_size is not None or args.critic_size is not None:
        if args.actor_size is not None and args.actor_size <= 0:
            parser.error("actor-size must be positive")

        if args.critic_size is not None and args.critic_size <= 0:
            parser.error("critic-size must be positive")

        # Copy policy_kwargs and net_arch before modifying them so the
        # baseline config remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        net_arch = dict(
            policy_kwargs.get(
                "net_arch",
                {
                    "pi": [64, 64],
                    "vf": [64, 64],
                },
            )
        )

        if args.actor_size is not None:
            net_arch["pi"] = [
                args.actor_size,
                args.actor_size,
            ]

        if args.critic_size is not None:
            net_arch["vf"] = [
                args.critic_size,
                args.critic_size,
            ]

        policy_kwargs["net_arch"] = net_arch
        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # INITIAL ACTION STANDARD DEVIATION
    # ------------------------------------------------------------------
    if args.log_std_init is not None:
        # Copy policy_kwargs before modifying it so the baseline config
        # remains untouched.
        policy_kwargs = dict(
            ppo_config.get("policy_kwargs", {})
        )

        policy_kwargs["log_std_init"] = args.log_std_init

        ppo_config["policy_kwargs"] = policy_kwargs

    # ------------------------------------------------------------------
    # gSDE EXPLORATION
    # ------------------------------------------------------------------
    if args.sde_sample_freq is not None and not args.use_sde:
        parser.error(
            "--sde-sample-freq requires --use-sde"
        )

    if args.use_sde:
        ppo_config["use_sde"] = True

        if args.sde_sample_freq is None:
            ppo_config["sde_sample_freq"] = 4
        else:
            if args.sde_sample_freq <= 0:
                parser.error(
                    "sde-sample-freq must be positive"
                )

            ppo_config["sde_sample_freq"] = (
                args.sde_sample_freq
            )

    # ------------------------------------------------------------------
    # IMPORT STABLE-BASELINES3
    # ------------------------------------------------------------------
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    # ------------------------------------------------------------------
    # CREATE RUN DIRECTORY
    # ------------------------------------------------------------------
    source_names = (
        "agent_b_config.py", "agent_b_env.py", "evaluate_agent_b_lane_state.py",
        "smooth_reward.py", "lane_state_dropout.py",
    )
    missing_sources = [name for name in source_names if not (ROOT / name).is_file()]
    if missing_sources:
        raise FileNotFoundError(f"Missing Agent B source files: {missing_sources}")
    run = run_path(args.run)
    run.mkdir(parents=True, exist_ok=False)

    checkpoints = run / "checkpoints"
    checkpoints.mkdir()

    (run / "source").mkdir()

    # Preserve the exact source files used for this run.
    # Snapshot the actual executing training script rather than assuming
    # it is named train_agent_b_lane_state.py.
    shutil.copy2(
        Path(__file__).resolve(),
        run / "source" / "train_agent_b_lane_state.py",
    )

    for name in (
        "agent_b_config.py",
        "agent_b_env.py",
        "evaluate_agent_b_lane_state.py",
        "smooth_reward.py",
        "lane_state_dropout.py",
    ):
        shutil.copy2(
            ROOT / name,
            run / "source" / name,
        )

    shutil.copy2(Path(__file__).resolve().parent / "lane_state_with_flag.py",
                 run / "source" / "lane_state_with_flag.py")

    # ------------------------------------------------------------------
    # RECORD GIT STATE
    # ------------------------------------------------------------------
    try:
        commit = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()

        status = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "status",
                "--short",
            ],
            text=True,
        )

    except (OSError, subprocess.CalledProcessError):
        commit = None
        status = (
            "Git unavailable; source snapshot preserved."
        )

    # ------------------------------------------------------------------
    # RUN METADATA
    # ------------------------------------------------------------------
    metadata = {
        "kind": "refined_lane_state_controlled_flag276",
        "missingness_flag": {"enabled": True, "index": 275, "meaning": "1=masked, 0=available"},
        "env_overrides": env_overrides,
        "splits": effective_splits,
        "ppo": ppo_config,
        "seed": args.seed,
        "lane_state_dropout": {
            "type": "paired_lane_state_burst_with_flag",
            "masked_indices": [1, 2],
            "feature_meanings": [
                "right road-boundary distance",
                "heading difference to current reference lane",
            ],
            "target_decision_fraction": args.lane_dropout_fraction,
            "burst_length_decisions": args.lane_dropout_burst,
            "mask_value": args.lane_mask_value,
            "independent_rng_seed": dropout_seed,
            "actual_policy_decisions": None,
            "actual_masked_decisions": None,
            "actual_masked_fraction": None,
        },
        "requested_steps": args.steps,
        "device": "cpu",
        "versions": versions(),
        "git_commit": commit,
        "git_status": status,
        "normalization": (
            "No VecNormalize; simulator-provided observations."
        ),
        "traffic_risk_reward": {
            "enabled": args.traffic_risk_weight > 0.0,
            "weight": args.traffic_risk_weight,
            "horizon_seconds": args.traffic_risk_horizon_s,
            "distance_threshold_m": args.traffic_risk_distance_m,
            "source": (
                "Exact policy-visible pre-action nearby-vehicle "
                "position/velocity slots only; no privileged simulator "
                "ground truth and no observation change."
            ),
            "aggregation": "maximum risk across visible nearby-vehicle slots",
            "model": "constant-relative-velocity closest approach",
        },
        "ttc_risk_reward": {
            "enabled": args.ttc_risk_weight > 0.0,
            "weight": args.ttc_risk_weight,
            "horizon_seconds": args.ttc_risk_horizon_s,
            "collision_radius_m": args.ttc_collision_radius_m,
            "source": (
                "Exact policy-visible pre-action nearby-vehicle "
                "position/velocity slots only; no privileged simulator "
                "ground truth and no observation change."
            ),
            "aggregation": "maximum TTC risk across visible forward/crossing vehicle slots",
            "model": (
                "constant-relative-velocity time to first entry into "
                "a center-to-center collision circle"
            ),
        },
        "smooth_driving_reward": {
            "enabled": (
                args.smooth_lane_weight > 0.0
                or args.smooth_heading_weight > 0.0
            ),
            "lane_weight": args.smooth_lane_weight,
            "heading_weight": args.smooth_heading_weight,
            "heading_scale_deg": args.smooth_heading_scale_deg,
            "source": (
                "Training-time simulator navigation/reference-lane "
                "geometry. Reward-only shaping; no observation change."
            ),
            "lane_model": (
                "clip(abs(reference_lateral) / "
                "(lane_width / 2), 0, 1)^2"
            ),
            "heading_model": (
                "clip(abs(reference_heading_error) / "
                "heading_scale, 0, 1)^2"
            ),
        },
        "status": "initializing",
    }

    write_json(
        run / "run.json",
        metadata,
    )

    # ------------------------------------------------------------------
    # CREATE REPRODUCIBLE TRAINING ENVIRONMENT
    # ------------------------------------------------------------------
    base_env = ReproducibleMetaDriveEnv(
        environment_config(
            "train",
            base=env_overrides,
            splits=effective_splits,
        ),
        training_seed=args.seed,
        traffic_risk_weight=args.traffic_risk_weight,
        traffic_risk_horizon_s=args.traffic_risk_horizon_s,
        traffic_risk_distance_m=args.traffic_risk_distance_m,
        ttc_risk_weight=args.ttc_risk_weight,
        ttc_risk_horizon_s=args.ttc_risk_horizon_s,
        ttc_collision_radius_m=args.ttc_collision_radius_m,
        smooth_lane_weight=args.smooth_lane_weight,
        smooth_heading_weight=args.smooth_heading_weight,
        smooth_heading_scale_deg=args.smooth_heading_scale_deg,
    )

    env = LaneStateBurstWithFlag(
        base_env,
        target_fraction=args.lane_dropout_fraction,
        burst_length=args.lane_dropout_burst,
        rng_seed=dropout_seed,
        mask_value=args.lane_mask_value,
    )

    burst_wrapper = env
    model = None
    start = time.perf_counter()

    try:
        # ------------------------------------------------------------------
        # VALIDATE AND RECORD ENVIRONMENT
        # ------------------------------------------------------------------
        _validate_flag_spaces(env)

        write_json(
            run / "effective_env_config.json",
            dict(base_env.config),
        )

        env = Monitor(
            env,
            filename=str(run / "train.monitor.csv"),
        )

        # ------------------------------------------------------------------
        # CREATE PPO MODEL
        # ------------------------------------------------------------------
        model = PPO(
            "MlpPolicy",
            env,
            device="cpu",
            verbose=1,
            seed=args.seed,
            **ppo_config,
        )

        model.set_logger(
            configure(
                str(run / "logs"),
                ["stdout", "csv"],
            )
        )

        # Save initial untrained policy.
        model.save(
            str(checkpoints / "untrained")
        )

        metadata["status"] = "training"

        write_json(
            run / "run.json",
            metadata,
        )

        # ------------------------------------------------------------------
        # TRAINING
        # ------------------------------------------------------------------
        risk_text = (
            "traffic-risk reward OFF"
            if args.traffic_risk_weight <= 0.0
            else (
                "traffic-risk reward ON "
                f"(weight={args.traffic_risk_weight:g}, "
                f"horizon={args.traffic_risk_horizon_s:g}s, "
                f"distance={args.traffic_risk_distance_m:g}m)"
            )
        )

        ttc_text = (
            "TTC reward OFF"
            if args.ttc_risk_weight <= 0.0
            else (
                "TTC reward ON "
                f"(weight={args.ttc_risk_weight:g}, "
                f"horizon={args.ttc_risk_horizon_s:g}s, "
                f"radius={args.ttc_collision_radius_m:g}m)"
            )
        )

        smooth_text = (
            "smooth reward OFF"
            if (
                args.smooth_lane_weight <= 0.0
                and args.smooth_heading_weight <= 0.0
            )
            else (
                "smooth reward ON "
                f"(lane={args.smooth_lane_weight:g}, "
                f"heading={args.smooth_heading_weight:g}, "
                f"heading_scale={args.smooth_heading_scale_deg:g}deg)"
            )
        )

        print(
            f"\nTraining {args.run}: "
            f"{args.steps:,} requested steps; CPU; "
            f"lane-state [1,2] outage {args.lane_dropout_fraction:.0%} / "
            f"{args.lane_dropout_burst} decisions / mask={args.lane_mask_value:g}; "
            f"{risk_text}; {ttc_text}; {smooth_text}.",
            flush=True,
        )

        callback = CheckpointCallback(
            save_freq=20_480,
            save_path=str(checkpoints),
            name_prefix="agent_b",
        )

        model.learn(
            total_timesteps=args.steps,
            callback=callback,
            log_interval=5,
        )

        # Save final policy after the final PPO optimization.
        model.save(
            str(checkpoints / "final")
        )

        metadata["status"] = "complete"

    # ------------------------------------------------------------------
    # INTERRUPTED RUN
    # ------------------------------------------------------------------
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"

        if model is not None:
            model.save(
                str(checkpoints / "interrupted")
            )

        print(
            "\nInterrupted checkpoint saved where "
            "model initialization succeeded.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # FAILED RUN
    # ------------------------------------------------------------------
    except Exception as error:
        metadata.update(
            status="failed",
            error=repr(error),
        )

        raise

    # ------------------------------------------------------------------
    # FINALIZE RUN METADATA
    # ------------------------------------------------------------------
    finally:
        metadata["lane_state_dropout"].update(burst_wrapper.statistics())
        metadata["elapsed_seconds"] = (
            time.perf_counter() - start
        )

        metadata["actual_steps"] = (
            int(model.num_timesteps)
            if model is not None
            else 0
        )

        metadata["overall_steps_per_second"] = (
            metadata["actual_steps"]
            / max(
                metadata["elapsed_seconds"],
                1e-9,
            )
        )

        write_json(
            run / "run.json",
            metadata,
        )

        env.close()

    # ------------------------------------------------------------------
    # FINAL STATUS
    # ------------------------------------------------------------------
    print(
        f"\nStatus: {metadata['status']} | "
        f"Actual steps: "
        f"{metadata['actual_steps']:,} | "
        f"Elapsed: "
        f"{metadata['elapsed_seconds']:.1f}s",
        flush=True,
    )

    print(
        f"Run saved: {run}",
        flush=True,
    )

    if metadata["status"] != "complete":
        raise SystemExit(130)


if __name__ == "__main__":
    main()