"""Lane-position and heading reward shaping for Agent A.

This module contains only the smooth-driving reward calculation.
It does not modify observations, actions, termination behavior, or PPO.

The reference-lane selection intentionally mirrors the validated geometry
logic used by failure_analysis.py.
"""

import math

import numpy as np


DEFAULT_LANE_WEIGHT = 0.10
DEFAULT_HEADING_WEIGHT = 0.05
DEFAULT_HEADING_SCALE_DEG = 15.0


def wrap_to_pi(angle):
    """Wrap an angle to [-pi, pi)."""
    return (
        float(angle) + math.pi
    ) % (2.0 * math.pi) - math.pi


def reference_lanes(vehicle):
    """Return MetaDrive's current navigation reference lanes."""
    navigation = getattr(
        vehicle,
        "navigation",
        None,
    )

    if navigation is None:
        return []

    lanes = getattr(
        navigation,
        "current_ref_lanes",
        None,
    )

    if not lanes:
        return []

    return list(lanes)


def selected_reference_lane(vehicle):
    """
    Select the same reference lane used by failure_analysis.py.

    Prefer the vehicle's current lane when that lane belongs to the
    navigation reference-lane set. Otherwise use the first reference lane.
    """
    lanes = reference_lanes(vehicle)

    if not lanes:
        return None

    current_lane = getattr(
        vehicle,
        "lane",
        None,
    )

    if current_lane in lanes:
        return current_lane

    return lanes[0]


def smooth_reward_components(
    vehicle,
    lane_weight=DEFAULT_LANE_WEIGHT,
    heading_weight=DEFAULT_HEADING_WEIGHT,
    heading_scale_deg=DEFAULT_HEADING_SCALE_DEG,
):
    """
    Calculate lane-centering and heading-alignment penalties.

    Returns diagnostic components as well as the combined penalty.

    lane_component:
        0 = centered
        1 = at or beyond approximately one half-lane-width

    heading_component:
        0 = aligned
        1 = heading error >= heading_scale_deg

    Components are squared so small normal deviations are inexpensive
    while large deviations receive increasingly stronger penalties.
    """

    lane = selected_reference_lane(
        vehicle
    )

    result = {
        "valid": False,
        "lateral_error_m": np.nan,
        "lane_width_m": np.nan,
        "heading_error_rad": np.nan,
        "heading_error_deg": np.nan,
        "normalized_lateral": np.nan,
        "normalized_heading": np.nan,
        "lane_component": 0.0,
        "heading_component": 0.0,
        "lane_penalty": 0.0,
        "heading_penalty": 0.0,
        "total_penalty": 0.0,
    }

    if lane is None:
        return result

    try:
        longitudinal, lateral = (
            lane.local_coordinates(
                vehicle.position
            )
        )

        longitudinal = float(
            longitudinal
        )
        lateral = float(
            lateral
        )

        lane_heading = float(
            lane.heading_theta_at(
                longitudinal
            )
        )

        heading_error = wrap_to_pi(
            float(vehicle.heading_theta)
            - lane_heading
        )

        navigation = getattr(
            vehicle,
            "navigation",
            None,
        )

        if navigation is None:
            return result

        lane_width = float(
            navigation.get_current_lane_width()
        )

        if lane_width <= 1e-9:
            return result

        heading_scale_rad = math.radians(
            float(heading_scale_deg)
        )

        if heading_scale_rad <= 1e-12:
            raise ValueError(
                "heading_scale_deg must be positive"
            )

        # ----------------------------------------------------------
        # LATERAL COMPONENT
        #
        # 0.0 = lane center
        # 1.0 = approximately at lane boundary
        # ----------------------------------------------------------
        normalized_lateral = float(
            np.clip(
                abs(lateral)
                / (lane_width / 2.0),
                0.0,
                1.0,
            )
        )

        lane_component = (
            normalized_lateral ** 2
        )

        # ----------------------------------------------------------
        # HEADING COMPONENT
        #
        # With the current 15-degree normalization:
        #
        #   0 deg   -> 0.00
        #   7.5 deg -> 0.25
        #   15 deg  -> 1.00
        # ----------------------------------------------------------
        normalized_heading = float(
            np.clip(
                abs(heading_error)
                / heading_scale_rad,
                0.0,
                1.0,
            )
        )

        heading_component = (
            normalized_heading ** 2
        )

        lane_penalty = (
            float(lane_weight)
            * lane_component
        )

        heading_penalty = (
            float(heading_weight)
            * heading_component
        )

        total_penalty = (
            lane_penalty
            + heading_penalty
        )

        result.update(
            {
                "valid": True,
                "lateral_error_m": lateral,
                "lane_width_m": lane_width,
                "heading_error_rad": (
                    heading_error
                ),
                "heading_error_deg": (
                    math.degrees(
                        heading_error
                    )
                ),
                "normalized_lateral": (
                    normalized_lateral
                ),
                "normalized_heading": (
                    normalized_heading
                ),
                "lane_component": (
                    lane_component
                ),
                "heading_component": (
                    heading_component
                ),
                "lane_penalty": (
                    lane_penalty
                ),
                "heading_penalty": (
                    heading_penalty
                ),
                "total_penalty": (
                    total_penalty
                ),
            }
        )

        return result

    except Exception:
        # Reference geometry can occasionally be unavailable around
        # simulator transitions. Missing geometry receives no shaping
        # rather than terminating the training episode.
        return result