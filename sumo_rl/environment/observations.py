"""Observation functions for traffic signals."""

from abc import abstractmethod

import numpy as np
from gymnasium import spaces

from .traffic_signal import TrafficSignal


class ObservationFunction:
    """Abstract base class for observation functions."""

    def __init__(self, ts: TrafficSignal):
        """Initialize observation function."""
        self.ts = ts

    @abstractmethod
    def __call__(self):
        """Subclasses must override this method."""
        pass

    @abstractmethod
    def observation_space(self):
        """Subclasses must override this method."""
        pass


class DefaultObservationFunction(ObservationFunction):
    """Default observation function for traffic signals."""

    def __init__(self, ts: TrafficSignal):
        """Initialize default observation function."""
        super().__init__(ts)

    def __call__(self) -> np.ndarray:
        """Return the default observation."""
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]  # one-hot encoding
        min_green = [0 if self.ts.time_since_last_phase_change < self.ts.min_green + self.ts.yellow_time else 1]
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()
        observation = np.array(phase_id + min_green + density + queue, dtype=np.float32)
        return observation

    def observation_space(self) -> spaces.Box:
        """Return the observation space."""
        return spaces.Box(
            low=np.zeros(self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes), dtype=np.float32),
            high=np.ones(self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes), dtype=np.float32),
        )


class VehicleTypeObservationFunction(ObservationFunction):
    """Observation function with per-vehicle-type information.

    This observation function extends the default observation by including
    per-lane vehicle counts broken down by vehicle type (small, medium, large).

    Useful for environments with heterogeneous vehicle types (e.g., Vietnamese traffic
    with motorcycles, cars, and trucks).
    """

    def __init__(self, ts: TrafficSignal, vehicle_types: list = None):
        """Initialize vehicle-type-aware observation function.

        Args:
            ts: The traffic signal object
            vehicle_types: List of vehicle type IDs to track.
                          Defaults to ['small_vehicle', 'medium_vehicle', 'large_vehicle']
        """
        super().__init__(ts)
        self.vehicle_types = vehicle_types or ['small_vehicle', 'medium_vehicle', 'large_vehicle']

    def __call__(self) -> np.ndarray:
        """Return the observation with per-type vehicle counts.

        Observation structure:
        [phase_one_hot, min_green,
         lane_1_density, ..., lane_n_density,
         lane_1_queue, ..., lane_n_queue,
         lane_1_small_density, lane_1_medium_density, lane_1_large_density,
         ...,
         lane_n_small_density, lane_n_medium_density, lane_n_large_density]
        """
        phase_id = [1 if self.ts.green_phase == i else 0 for i in range(self.ts.num_green_phases)]
        min_green = [0 if self.ts.time_since_last_phase_change < self.ts.min_green + self.ts.yellow_time else 1]
        density = self.ts.get_lanes_density()
        queue = self.ts.get_lanes_queue()

        # Get per-type vehicle densities for each lane
        type_densities = []
        for lane in self.ts.lanes:
            lane_type_counts = self.ts.get_lane_vehicle_type_counts(lane, self.vehicle_types)
            lane_capacity = self.ts.lanes_length[lane] / (self.ts.MIN_GAP + self.ts.sumo.lane.getLastStepLength(lane))

            # Normalize counts to [0, 1] densities
            for vtype in self.vehicle_types:
                type_density = min(1.0, lane_type_counts.get(vtype, 0) / lane_capacity)
                type_densities.append(type_density)

        observation = np.array(phase_id + min_green + density + queue + type_densities, dtype=np.float32)
        return observation

    def observation_space(self) -> spaces.Box:
        """Return the observation space.

        Dimensions:
        - num_green_phases (one-hot phase)
        - 1 (min_green flag)
        - len(lanes) (density per lane)
        - len(lanes) (queue per lane)
        - len(lanes) * len(vehicle_types) (per-type density for each lane)
        """
        num_vehicle_type_features = len(self.ts.lanes) * len(self.vehicle_types)
        total_size = self.ts.num_green_phases + 1 + 2 * len(self.ts.lanes) + num_vehicle_type_features

        return spaces.Box(
            low=np.zeros(total_size, dtype=np.float32),
            high=np.ones(total_size, dtype=np.float32),
        )
