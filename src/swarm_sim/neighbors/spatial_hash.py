"""Spatial hash neighbor search - O(n) average case, much faster than brute force for large swarms."""

import numpy as np
from typing import Dict, List, Tuple


class SpatialHash:
    """
    Spatial hashing for efficient neighbor queries.
    
    Time complexity: O(n) average case
    Space complexity: O(n)
    
    Suitable for swarms with 10k+ boids.
    """
    
    def __init__(self, cell_size: float):
        """
        Initialize spatial hash.
        
        Args:
            cell_size: Size of hash cells (should be ~2x vision radius for best performance)
        """
        self.cell_size = cell_size
        self.grid: Dict[Tuple[int, int, int], List[int]] = {}
    
    def build(self, positions: np.ndarray):
        """
        Build spatial hash from positions.
        
        Args:
            positions: (N, 3) array of boid positions
        """
        self.grid.clear()
        
        for i, pos in enumerate(positions):
            cell_key = self._get_cell_key(pos)
            
            if cell_key not in self.grid:
                self.grid[cell_key] = []
            
            self.grid[cell_key].append(i)
    
    def find_neighbors(
        self,
        positions: np.ndarray,
        query_pos: np.ndarray,
        radius: float,
    ) -> np.ndarray:
        """
        Find neighbors within radius of query position.
        
        Args:
            positions: (N, 3) array of all positions
            query_pos: (3,) query position
            radius: Search radius
            
        Returns:
            Array of neighbor indices
        """
        neighbors = []
        query_cell = self._get_cell_key(query_pos)
        
        # Check neighboring cells
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    neighbor_cell = (
                        query_cell[0] + dx,
                        query_cell[1] + dy,
                        query_cell[2] + dz,
                    )
                    
                    if neighbor_cell in self.grid:
                        for idx in self.grid[neighbor_cell]:
                            distance = np.linalg.norm(positions[idx] - query_pos)
                            if distance <= radius and distance > 0:
                                neighbors.append(idx)
        
        return np.array(neighbors, dtype=int)
    
    def find_neighbors_all(
        self,
        positions: np.ndarray,
        radius: float,
    ) -> np.ndarray:
        """
        Find neighbors for all positions.
        
        Args:
            positions: (N, 3) array of positions
            radius: Search radius
            
        Returns:
            List of arrays, where each array contains neighbor indices for that boid
        """
        self.build(positions)
        
        neighbors_list = []
        for i, pos in enumerate(positions):
            neighbors = self.find_neighbors(positions, pos, radius)
            neighbors_list.append(neighbors)
        
        return np.array(neighbors_list, dtype=object)
    
    def _get_cell_key(self, position: np.ndarray) -> Tuple[int, int, int]:
        """Get grid cell key for a position."""
        return tuple(np.floor(position / self.cell_size).astype(int))


class SpatialHashNeighbors:
    """
    High-performance neighbor search using spatial hashing.
    Automatically chooses optimal cell size based on vision radius.
    """
    
    def __init__(self, cell_size: float = None):
        """
        Initialize spatial hash neighbor search.
        
        Args:
            cell_size: Size of hash cells (None = auto-select based on vision radius)
        """
        self.cell_size = cell_size
        self.spatial_hash = None
    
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
            include_self: Whether to include the boid itself (ignored for spatial hash)
            
        Returns:
            List of arrays, where each array contains neighbor indices for that boid
        """
        # Auto-select cell size if not set
        if self.cell_size is None:
            cell_size = max(radius * 0.5, 1.0)
        else:
            cell_size = self.cell_size
        
        # Create or update spatial hash
        if self.spatial_hash is None or self.spatial_hash.cell_size != cell_size:
            self.spatial_hash = SpatialHash(cell_size)
        
        # Find neighbors for all boids
        return self.spatial_hash.find_neighbors_all(positions, radius)
