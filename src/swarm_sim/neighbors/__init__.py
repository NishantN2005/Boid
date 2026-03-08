"""Neighbor search module for efficient proximity queries."""

from .brute_force import BruteForceNeighbors
from .spatial_hash import SpatialHashNeighbors

__all__ = ['BruteForceNeighbors', 'SpatialHashNeighbors']
