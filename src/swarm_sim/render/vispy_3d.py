"""High-performance 3D visualization using Vispy.

Vispy is much faster than matplotlib and better suited for large particle systems.
Install with: pip install vispy
"""

import numpy as np
from typing import Optional, Tuple, Callable

try:
    from vispy import scene, app, color
    from vispy.scene import visuals
    VISPY_AVAILABLE = True
except ImportError:
    VISPY_AVAILABLE = False


class Vispy3DRenderer:
    """
    High-performance 3D renderer using Vispy for boids visualization.
    
    Vispy is optimized for rendering large numbers of particles and provides
    much better performance than matplotlib for swarms with >1000 boids.
    """
    
    def __init__(
        self,
        world_size: Tuple[float, float, float] = (100, 100, 100),
        window_size: Tuple[int, int] = (1200, 900),
        show_axes: bool = True,
    ):
        """
        Initialize the Vispy 3D renderer.
        
        Args:
            world_size: (width, height, depth) of the simulation world
            window_size: Size of the window (width, height)
            show_axes: Whether to display coordinate axes
            
        Raises:
            ImportError: If Vispy is not installed
        """
        if not VISPY_AVAILABLE:
            raise ImportError(
                "Vispy is required for high-performance rendering. "
                "Install with: pip install vispy"
            )
        
        self.world_size = world_size
        self.window_size = window_size
        self.show_axes = show_axes
        
        # Create canvas and view
        self.canvas = scene.SceneCanvas(
            title='3D Boids Simulation (Vispy)',
            size=window_size,
            show=True,
        )
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = 'turntable'
        self.view.camera.distance = max(world_size) * 1.5
        
        # Create marker visual for boids
        self.markers = visuals.Markers(parent=self.view.scene)
        self.markers.set_gl_state('additive', depth_test=True)
        
        # Set up world boundaries
        self._setup_boundaries()
        
        # Add axes if requested
        if show_axes:
            self._setup_axes()
    
    def _setup_boundaries(self):
        """Draw the simulation world boundaries."""
        # Define the 8 corners of the box
        corners = np.array([
            [0, 0, 0],
            [self.world_size[0], 0, 0],
            [self.world_size[0], self.world_size[1], 0],
            [0, self.world_size[1], 0],
            [0, 0, self.world_size[2]],
            [self.world_size[0], 0, self.world_size[2]],
            [self.world_size[0], self.world_size[1], self.world_size[2]],
            [0, self.world_size[1], self.world_size[2]],
        ])
        
        # Define the 12 edges of the box
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # Top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # Vertical edges
        ]
        
        # Draw edges
        for start, end in edges:
            points = np.array([corners[start], corners[end]])
            line = visuals.Line(
                pos=points,
                color=(0.5, 0.5, 0.5, 0.5),
                parent=self.view.scene,
            )
    
    def _setup_axes(self):
        """Draw coordinate axes."""
        axis_length = min(self.world_size) * 0.3
        
        # X-axis (red)
        axis_x = visuals.Line(
            pos=np.array([[0, 0, 0], [axis_length, 0, 0]]),
            color=(1, 0, 0, 1),
            width=2,
            parent=self.view.scene,
        )
        
        # Y-axis (green)
        axis_y = visuals.Line(
            pos=np.array([[0, 0, 0], [0, axis_length, 0]]),
            color=(0, 1, 0, 1),
            width=2,
            parent=self.view.scene,
        )
        
        # Z-axis (blue)
        axis_z = visuals.Line(
            pos=np.array([[0, 0, 0], [0, 0, axis_length]]),
            color=(0, 0, 1, 1),
            width=2,
            parent=self.view.scene,
        )
    
    def render_frame(
        self,
        positions: np.ndarray,
        velocities: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
        size: float = 10.0,
    ):
        """
        Render a single frame.
        
        Args:
            positions: (N, 3) array of boid positions
            velocities: (N, 3) array of boid velocities (optional, for coloring)
            colors: (N, 3) or (N, 4) array of RGB/RGBA colors for each boid
            size: Marker size for boids
        """
        # Determine colors
        if colors is None:
            if velocities is not None:
                # Color by speed
                speeds = np.linalg.norm(velocities, axis=1)
                speeds_norm = (speeds - speeds.min()) / (speeds.max() - speeds.min() + 1e-6)
                colors_hsv = np.column_stack([
                    speeds_norm * 0.6,  # Hue: blue to red
                    np.ones_like(speeds_norm),  # Saturation
                    np.ones_like(speeds_norm),  # Value
                ])
                # Convert HSV to RGB (simple approximation)
                colors = self._hsv_to_rgb(colors_hsv)
            else:
                colors = np.ones((len(positions), 4)) * np.array([0, 0.5, 1, 1])
        
        # Ensure colors have alpha channel
        if colors.shape[1] == 3:
            colors = np.column_stack([colors, np.ones(len(colors))])
        
        # Update markers
        self.markers.set_data(positions, size=size, face_color=colors)
        self.canvas.update()
    
    @staticmethod
    def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
        """Convert HSV colors to RGB."""
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        c = v * s
        hp = h * 6
        x = c * (1 - np.abs(np.fmod(hp, 2) - 1))
        
        rgb = np.zeros((len(hsv), 3))
        
        mask0 = (hp >= 0) & (hp < 1)
        mask1 = (hp >= 1) & (hp < 2)
        mask2 = (hp >= 2) & (hp < 3)
        mask3 = (hp >= 3) & (hp < 4)
        mask4 = (hp >= 4) & (hp < 5)
        mask5 = (hp >= 5) & (hp <= 6)
        
        rgb[mask0] = np.column_stack([c[mask0], x[mask0], np.zeros(mask0.sum())])
        rgb[mask1] = np.column_stack([x[mask1], c[mask1], np.zeros(mask1.sum())])
        rgb[mask2] = np.column_stack([np.zeros(mask2.sum()), c[mask2], x[mask2]])
        rgb[mask3] = np.column_stack([np.zeros(mask3.sum()), x[mask3], c[mask3]])
        rgb[mask4] = np.column_stack([x[mask4], np.zeros(mask4.sum()), c[mask4]])
        rgb[mask5] = np.column_stack([c[mask5], np.zeros(mask5.sum()), x[mask5]])
        
        m = v - c
        rgb += m[:, np.newaxis]
        
        return rgb
    
    def run(self):
        """Start the event loop."""
        app.run()
    
    def show(self):
        """Show the window (alias for run)."""
        self.run()
    
    def close(self):
        """Close the window."""
        self.canvas.close()


class RendererFactory:
    """Factory for creating the appropriate renderer based on particle count."""
    
    @staticmethod
    def create(
        num_boids: int,
        world_size: Tuple[float, float, float] = (100, 100, 100),
        prefer_vispy: bool = False,
    ):
        """
        Create an appropriate renderer based on the number of boids.
        
        Args:
            num_boids: Number of boids to render
            world_size: Size of the simulation world
            prefer_vispy: Force Vispy if available, regardless of particle count
            
        Returns:
            A renderer instance (Vispy3DRenderer if available and recommended,
            otherwise Matplotlib3DRenderer)
        """
        # Use Vispy for large swarms if available
        if (prefer_vispy or num_boids > 1000) and VISPY_AVAILABLE:
            return Vispy3DRenderer(world_size=world_size)
        
        # Fall back to matplotlib
        from matplotlib_3d import Matplotlib3DRenderer
        return Matplotlib3DRenderer(world_size=world_size)
