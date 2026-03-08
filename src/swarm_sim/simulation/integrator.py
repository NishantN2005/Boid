"""Physics integrator for numerical time stepping."""

import numpy as np
from typing import Tuple


class Integrator:
    """Base class for physics integrators."""
    
    def step(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Perform one integration step."""
        raise NotImplementedError


class EulerIntegrator(Integrator):
    """Simple Euler integration: p(t+dt) = p(t) + v(t)*dt, v(t+dt) = v(t) + a(t)*dt"""
    
    def step(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform Euler integration step.
        
        Args:
            positions: (N, 3) array of positions
            velocities: (N, 3) array of velocities
            accelerations: (N, 3) array of accelerations
            dt: Time step
            
        Returns:
            Tuple of (new_positions, new_velocities)
        """
        new_velocities = velocities + accelerations * dt
        new_positions = positions + velocities * dt
        return new_positions, new_velocities


class VelocityVerletIntegrator(Integrator):
    """
    Velocity Verlet integration: more stable than Euler.
    
    p(t+dt) = p(t) + v(t)*dt + 0.5*a(t)*dt²
    v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt
    """
    
    def __init__(self):
        """Initialize integrator."""
        self.last_accelerations = None
    
    def step(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform Velocity Verlet integration step.
        
        Args:
            positions: (N, 3) array of positions
            velocities: (N, 3) array of velocities
            accelerations: (N, 3) array of accelerations
            dt: Time step
            
        Returns:
            Tuple of (new_positions, new_velocities)
        """
        # Position update
        new_positions = (
            positions + velocities * dt + 0.5 * accelerations * dt ** 2
        )
        
        # For velocity update, we need accelerations at t+dt
        # This will be provided by the caller
        if self.last_accelerations is not None:
            new_velocities = (
                velocities
                + 0.5 * (self.last_accelerations + accelerations) * dt
            )
        else:
            # First step, use simple Euler
            new_velocities = velocities + accelerations * dt
        
        self.last_accelerations = accelerations.copy()
        return new_positions, new_velocities


class SemiImplicitEulerIntegrator(Integrator):
    """
    Semi-implicit Euler: update velocity first, then position.
    More stable for stiff systems than standard Euler.
    """
    
    def step(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        accelerations: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform semi-implicit Euler integration step.
        
        Args:
            positions: (N, 3) array of positions
            velocities: (N, 3) array of velocities
            accelerations: (N, 3) array of accelerations
            dt: Time step
            
        Returns:
            Tuple of (new_positions, new_velocities)
        """
        # Update velocity first
        new_velocities = velocities + accelerations * dt
        # Then update position using new velocity
        new_positions = positions + new_velocities * dt
        return new_positions, new_velocities
