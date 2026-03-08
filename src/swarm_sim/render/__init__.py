"""Rendering module for 3D boids visualization."""

from .matplotlib_3d import Matplotlib3DRenderer

try:
    from .vispy_3d import Vispy3DRenderer, RendererFactory
except ImportError:
    Vispy3DRenderer = None
    
    class RendererFactory:
        @staticmethod
        def create(*args, **kwargs):
            return Matplotlib3DRenderer()

__all__ = [
    'Matplotlib3DRenderer',
    'Vispy3DRenderer',
    'RendererFactory',
]
