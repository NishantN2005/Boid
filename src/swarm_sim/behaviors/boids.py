"""Boids behavior implementation."""

import numpy as np
from typing import Optional, Callable


class Boids:
    """
    Boids flocking behavior implementation.
    
    Implements the classic three rules of boids:
    1. Separation: avoid crowding nearby flockmates
    2. Alignment: steer towards the average heading of nearby flockmates
    3. Cohesion: steer to move toward the average location of nearby flockmates
    """
    
    def __init__(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        config: dict,
        neighbor_search: Optional[Callable] = None,
    ):
        """
        Initialize boids.
        
        Args:
            positions: (N, 3) array of initial positions
            velocities: (N, 3) array of initial velocities
            config: Configuration dictionary with boid parameters
            neighbor_search: Function to find neighbors (optional, for optimization)
        """
        self.positions = positions.copy()
        self.velocities = velocities.copy()
        self.config = config
        self.neighbor_search = neighbor_search
        self.num_boids = len(positions)
        
        # Unpack configuration
        self.vision_radius = config.get('vision_radius', 4.0)
        self.separation_radius = config.get('separation_radius', 1.2)
        self.max_speed = config.get('max_speed', 3.0)
        self.max_accel = config.get('max_accel', 1.5)
        self.weight_separation = config.get('weight_separation', 1.8)
        self.weight_alignment = config.get('weight_alignment', 1.0)
        self.weight_cohesion = config.get('weight_cohesion', 0.9)
        self.weight_noise = config.get('weight_noise', 0.05)
    
    def update(self, dt: float, neighbors: Optional[np.ndarray] = None):
        """
        Update boid velocities and positions based on flocking rules.
        
        Args:
            dt: Time step
            neighbors: (N, M) array of neighbor indices for each boid (optional)
        """
        # Compute accelerations based on flocking rules
        accelerations = np.zeros_like(self.velocities)
        
        for i in range(self.num_boids):
            # Find neighbors if not provided
            if neighbors is None:
                distances = np.linalg.norm(
                    self.positions - self.positions[i], axis=1
                )
                neighbor_indices = np.where(
                    (distances < self.vision_radius) & (distances > 0)
                )[0]
            else:
                neighbor_indices = neighbors[i]
            
            if len(neighbor_indices) == 0:
                continue
            
            neighbor_positions = self.positions[neighbor_indices]
            neighbor_velocities = self.velocities[neighbor_indices]
            distances = np.linalg.norm(
                neighbor_positions - self.positions[i], axis=1
            )
            
            # Rule 1: Separation (avoid crowding neighbors)
            separation = self._apply_separation(
                self.positions[i],
                neighbor_positions,
                distances,
            )
            
            # Rule 2: Alignment (steer towards average heading)
            alignment = self._apply_alignment(neighbor_velocities)
            
            # Rule 3: Cohesion (steer to move toward average location)
            cohesion = self._apply_cohesion(
                self.positions[i],
                neighbor_positions,
            )
            
            # Apply weights and combine
            acceleration = (
                self.weight_separation * separation
                + self.weight_alignment * alignment
                + self.weight_cohesion * cohesion
            )
            
            # Add noise
            if self.weight_noise > 0:
                noise = np.random.randn(3) * self.weight_noise
                acceleration += noise
            
            # Limit acceleration
            accel_magnitude = np.linalg.norm(acceleration)
            if accel_magnitude > self.max_accel:
                acceleration = (acceleration / accel_magnitude) * self.max_accel
            
            accelerations[i] = acceleration
        
        # Update velocities and positions
        self.velocities += accelerations * dt
        
        # Limit speed
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        speeds = np.where(speeds > self.max_speed, self.max_speed, speeds)
        self.velocities = self.velocities / (np.linalg.norm(self.velocities, axis=1, keepdims=True) + 1e-6) * speeds
        
        self.positions += self.velocities * dt
    
    def _apply_separation(
        self,
        position: np.ndarray,
        neighbor_positions: np.ndarray,
        distances: np.ndarray,
    ) -> np.ndarray:
        """Separation rule: steer to avoid crowding local flockmates."""
        separation_mask = distances < self.separation_radius
        
        if not separation_mask.any():
            return np.array([0.0, 0.0, 0.0])
        
        # Calculate vector away from neighbors
        diff = position - neighbor_positions[separation_mask]
        diff_normalized = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-6)
        
        # Weight by inverse distance
        weights = 1.0 / (distances[separation_mask] + 1e-6)
        weighted_diff = diff_normalized * weights[:, np.newaxis]
        
        separation = np.sum(weighted_diff, axis=0)
        return separation / (len(neighbor_positions) + 1e-6)
    
    def _apply_alignment(self, neighbor_velocities: np.ndarray) -> np.ndarray:
        """Alignment rule: steer towards the average heading of local flockmates."""
        if len(neighbor_velocities) == 0:
            return np.array([0.0, 0.0, 0.0])
        
        avg_velocity = np.mean(neighbor_velocities, axis=0)
        return (avg_velocity - np.linalg.norm(self.velocities)) * 0.01
    
    def _apply_cohesion(
        self,
        position: np.ndarray,
        neighbor_positions: np.ndarray,
    ) -> np.ndarray:
        """Cohesion rule: steer to move toward the average location of local flockmates."""
        if len(neighbor_positions) == 0:
            return np.array([0.0, 0.0, 0.0])
        
        center_mass = np.mean(neighbor_positions, axis=0)
        return (center_mass - position) * 0.01