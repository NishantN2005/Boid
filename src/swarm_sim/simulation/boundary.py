"""Boundary conditions for the simulation world."""

import numpy as np
from typing import Tuple


class BoundaryCondition:
    """Base class for boundary conditions."""
    
    def apply(self, positions: np.ndarray, world_bounds: np.ndarray) -> np.ndarray:
        """Apply boundary condition to positions."""
        raise NotImplementedError


class WrappingBoundary(BoundaryCondition):
    """Wrap-around boundary: entities exit one side and enter the opposite side."""
    
    def apply(self, positions: np.ndarray, world_bounds: np.ndarray) -> np.ndarray:
        """
        Apply wrapping boundary condition.
        
        Args:
            positions: (N, 3) array of positions
            world_bounds: (3,) array of [x_max, y_max, z_max]
            
        Returns:
            Updated positions with wrapping applied
        """
        wrapped = positions.copy()
        for dim in range(3):
            wrapped[:, dim] = np.mod(wrapped[:, dim], world_bounds[dim])
        return wrapped


class BouncingBoundary(BoundaryCondition):
    """Bouncing boundary: entities reflect off boundaries."""
    
    def __init__(self, damping: float = 0.9):
        """
        Initialize bouncing boundary.
        
        Args:
            damping: Energy loss on bounce (0-1, where 1 = no loss)
        """
        self.damping = damping
    
    def apply(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        world_bounds: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply bouncing boundary condition.
        
        Args:
            positions: (N, 3) array of positions
            velocities: (N, 3) array of velocities
            world_bounds: (3,) array of [x_max, y_max, z_max]
            
        Returns:
            Tuple of (updated positions, updated velocities)
        """
        new_positions = positions.copy()
        new_velocities = velocities.copy()
        
        for dim in range(3):
            # Bounce off lower boundary
            out_of_bounds = new_positions[:, dim] < 0
            new_positions[out_of_bounds, dim] = -new_positions[out_of_bounds, dim]
            new_velocities[out_of_bounds, dim] *= -self.damping
            
            # Bounce off upper boundary
            out_of_bounds = new_positions[:, dim] > world_bounds[dim]
            new_positions[out_of_bounds, dim] = (
                2 * world_bounds[dim] - new_positions[out_of_bounds, dim]
            )
            new_velocities[out_of_bounds, dim] *= -self.damping
        
        return new_positions, new_velocities


class CylinderBoundary(BoundaryCondition):
    """Cylindrical boundary with wrapping on z-axis."""
    
    def apply(
        self,
        positions: np.ndarray,
        world_bounds: np.ndarray,
    ) -> np.ndarray:
        """
        Apply cylindrical boundary condition.
        
        Args:
            positions: (N, 3) array of positions
            world_bounds: (3,) array where radius = world_bounds[0], height = world_bounds[2]
            
        Returns:
            Updated positions
        """
        new_positions = positions.copy()
        
        # Wrap z coordinate
        new_positions[:, 2] = np.mod(new_positions[:, 2], world_bounds[2])
        
        # Handle XY cylindrically - reflect off cylinder wall
        radius = world_bounds[0]
        center = np.array([radius / 2, radius / 2, 0])
        
        # Calculate distance from center in XY plane
        xy_positions = new_positions[:, :2]
        distances = np.linalg.norm(xy_positions - center[:2], axis=1)
        
        # Reflect points outside cylinder
        outside = distances > radius
        if outside.any():
            directions = (xy_positions[outside] - center[:2]) / (distances[outside, np.newaxis] + 1e-6)
            new_positions[outside, :2] = center[:2] + directions * radius
        
        return new_positions
