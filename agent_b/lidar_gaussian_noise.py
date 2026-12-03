"""Observation-only Gaussian noise for MetaDrive raw LiDAR.

Perturbs only observation indices 35:275 (240 LiDAR rays). Non-LiDAR values
0:35 are left unchanged.

MetaDrive LiDAR rays are normalized to [0, 1]. For a configured LiDAR range
D meters, Gaussian range noise with standard deviation sigma_m meters is added
as normalized noise sigma_m / D and then clipped back to [0, 1].

The wrapper owns a separate RNG so LiDAR corruption is reproducible and does
not consume PPO or simulator randomness.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class LidarGaussianNoise(gym.Wrapper):
    FIRST_LIDAR = 35
    LAST_LIDAR = 275
    EXPECTED_OBS_SHAPE = (275,)

    def __init__(
        self,
        env: gym.Env,
        sigma_m: float,
        lidar_distance_m: float = 50.0,
        rng_seed: int = 3_000_033,
    ):
        super().__init__(env)

        self.sigma_m = float(sigma_m)
        self.lidar_distance_m = float(lidar_distance_m)
        self.rng_seed = int(rng_seed)

        if self.sigma_m < 0.0:
            raise ValueError("sigma_m must be nonnegative")
        if self.lidar_distance_m <= 0.0:
            raise ValueError("lidar_distance_m must be positive")
        if self.rng_seed < 0:
            raise ValueError("rng_seed must be nonnegative")

        self.sigma_normalized = self.sigma_m / self.lidar_distance_m
        self.rng = np.random.default_rng(self.rng_seed)

        self.policy_decisions = 0
        self.noisy_decisions = 0
        self.total_lidar_values = 0
        self.clipped_lidar_values = 0
        self.sum_abs_noise_m = 0.0
        self.sum_sq_noise_m = 0.0
        self.noise_samples = 0

    def set_rng_seed(self, rng_seed: int) -> None:
        """Reset only the LiDAR-corruption RNG."""
        rng_seed = int(rng_seed)
        if rng_seed < 0:
            raise ValueError("rng_seed must be nonnegative")
        self.rng_seed = rng_seed
        self.rng = np.random.default_rng(rng_seed)

    def _corrupt_policy_observation(self, observation):
        obs = np.asarray(observation)

        if obs.shape != self.EXPECTED_OBS_SHAPE:
            raise ValueError(
                f"Expected {self.EXPECTED_OBS_SHAPE} observation, got {obs.shape}"
            )

        self.policy_decisions += 1

        # Exact clean-control condition.
        if self.sigma_m == 0.0:
            return observation

        clean_lidar = np.asarray(
            obs[self.FIRST_LIDAR:self.LAST_LIDAR],
            dtype=np.float64,
        )

        if clean_lidar.shape != (240,):
            raise ValueError(
                f"Expected 240 LiDAR values, got {clean_lidar.shape}"
            )

        noise_normalized = self.rng.normal(
            loc=0.0,
            scale=self.sigma_normalized,
            size=clean_lidar.shape,
        )

        preclip = clean_lidar + noise_normalized
        clipped = np.clip(preclip, 0.0, 1.0)

        noisy = np.array(obs, copy=True)
        noisy[self.FIRST_LIDAR:self.LAST_LIDAR] = clipped

        noise_m = noise_normalized * self.lidar_distance_m
        self.sum_abs_noise_m += float(np.abs(noise_m).sum())
        self.sum_sq_noise_m += float(np.square(noise_m).sum())
        self.noise_samples += int(noise_m.size)

        self.total_lidar_values += int(preclip.size)
        self.clipped_lidar_values += int(
            np.count_nonzero((preclip < 0.0) | (preclip > 1.0))
        )
        self.noisy_decisions += 1

        return noisy

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._corrupt_policy_observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        # No policy action is selected from a terminal observation.
        if not (terminated or truncated):
            observation = self._corrupt_policy_observation(observation)

        return observation, reward, terminated, truncated, info

    def statistics(self):
        if self.noise_samples:
            mean_abs_noise_m = self.sum_abs_noise_m / self.noise_samples
            rms_noise_m = np.sqrt(self.sum_sq_noise_m / self.noise_samples)
        else:
            mean_abs_noise_m = 0.0
            rms_noise_m = 0.0

        return {
            "type": "continuous_gaussian_lidar_range_noise",
            "lidar_python_slice": "35:275",
            "lidar_ray_count": 240,
            "lidar_distance_m": self.lidar_distance_m,
            "sigma_m": self.sigma_m,
            "sigma_normalized": self.sigma_normalized,
            "rng_seed": self.rng_seed,
            "actual_policy_decisions": self.policy_decisions,
            "actual_noisy_decisions": self.noisy_decisions,
            "actual_noisy_fraction": (
                self.noisy_decisions / self.policy_decisions
                if self.policy_decisions
                else 0.0
            ),
            "total_lidar_values": self.total_lidar_values,
            "clipped_lidar_values": self.clipped_lidar_values,
            "clipped_lidar_fraction": (
                self.clipped_lidar_values / self.total_lidar_values
                if self.total_lidar_values
                else 0.0
            ),
            "sampled_mean_abs_noise_m": float(mean_abs_noise_m),
            "sampled_rms_noise_m": float(rms_noise_m),
        }
