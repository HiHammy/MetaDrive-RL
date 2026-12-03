import numpy as np
from .lidar_gaussian_noise import LidarGaussianNoise


class LidarGaussianValidReturns(LidarGaussianNoise):
    """Gaussian range noise on detected LiDAR returns only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.valid_return_values = 0
        self.no_return_values = 0

    def _corrupt_policy_observation(self, observation):
        obs = np.asarray(observation)

        if obs.shape != self.EXPECTED_OBS_SHAPE:
            raise ValueError(f"Unexpected observation shape: {obs.shape}")

        lidar = np.asarray(
            obs[self.FIRST_LIDAR:self.LAST_LIDAR],
            dtype=np.float64
        )

        if not np.all(np.isfinite(lidar)):
            raise ValueError("Non-finite LiDAR values")

        if np.any((lidar < 0) | (lidar > 1)):
            raise ValueError("LiDAR values outside [0, 1]")

        self.policy_decisions += 1

        if self.sigma_m == 0:
            return observation

        valid = lidar < 1.0
        n = int(np.count_nonzero(valid))

        self.valid_return_values += n
        self.no_return_values += len(lidar) - n

        if n == 0:
            return observation

        noise = self.rng.normal(
            0.0, self.sigma_normalized, size=n
        )

        preclip = lidar[valid] + noise
        clipped = np.clip(preclip, 0.0, 1.0)

        result = np.array(obs, copy=True)
        result_lidar = result[self.FIRST_LIDAR:self.LAST_LIDAR]
        result_lidar[valid] = clipped

        noise_m = noise * self.lidar_distance_m
        self.sum_abs_noise_m += float(np.abs(noise_m).sum())
        self.sum_sq_noise_m += float(np.square(noise_m).sum())
        self.noise_samples += n

        self.total_lidar_values += n
        self.clipped_lidar_values += int(
            np.count_nonzero((preclip < 0) | (preclip > 1))
        )
        self.noisy_decisions += 1

        return result

    def statistics(self):
        stats = super().statistics()
        stats["type"] = "gaussian_valid_returns_only"
        stats["valid_return_values"] = self.valid_return_values
        stats["no_return_values"] = self.no_return_values
        stats["clipped_lidar_fraction_basis"] = "valid returns only"
        return stats
