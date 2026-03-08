"""Brute force neighbor search - O(n²) but simple and effective for small to medium swarms."""

import numpy as np
from typing import Optional


class BruteForceNeighbors:
    """
    Simple brute-force neighbor search.
    
    Time complexity: O(n²)
    Space complexity: O(n)
    
    Suitable for swarms up to ~10k boids. For larger swarms, use spatial hashing.
    """
    
    def find_neighbors(
        self,
        positions: np.ndarray,
        radius: float,
        include_self: bool = False,
    ) -> np.ndarray:
        """
        Find all neighbors within a given radius for each boid.
        
        Args:
            positions: (N, 3) array of boid positions
            radius: Search radius
            include_self: Whether to include the boid itself in neighbors
            
        Returns:
            (N, M) array where each row contains neighbor indices for that boid.
            Rows may have different lengths, padded with -1.
        """
        n = len(positions)
        neighbors_list = []
        
        for i in range(n):
            # Calculate distances to all other boids
            distances = np.linalg.norm(positions - positions[i], axis=1)
            
            # Find neighbors within radius
            if include_self:
                neighbor_mask = distances <= radius
            else:
                neighbor_mask = (distances <= radius) & (distances > 0)
            
            neighbor_indices = np.where(neighbor_mask)[0]
            neighbors_list.append(neighbor_indices)
        
        # Return as list (variable-length neighbors per boid)
        return np.array(neighbors_list, dtype=object)
    
    def find_k_nearest(
        self,
        positions: np.ndarray,
        k: int,
    ) -> np.ndarray:
        """
        Find the k nearest neighbors for each boid.
        
        Args:
            positions: (N, 3) array of boid positions
            k: Number of nearest neighbors to find
            
        Returns:
            (N, k) array of neighbor indices
        """
        n = len(positions)
        neighbors = np.zeros((n, k), dtype=int)
        
        for i in range(n):
            # Calculate distances to all other boids
            distances = np.linalg.norm(positions - positions[i], axis=1)
            
            # Find k nearest (excluding self)
            # Set distance to self to infinity to exclude it
            distances[i] = np.inf
            
            k_nearest_indices = np.argsort(distances)[:k]
            neighbors[i] = k_nearest_indices
        
        return neighbors
