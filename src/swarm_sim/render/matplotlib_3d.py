"""3D matplotlib rendering for boids simulation."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional, Callable, Tuple


class Matplotlib3DRenderer:
    """
    3D renderer using matplotlib for boids visualization.
    
    This renderer is suitable for simulations with moderate numbers of boids.
    For very large swarms (>10k boids), consider using Vispy3DRenderer instead.
    """
    
    def __init__(
        self,
        world_size: Tuple[float, float, float] = (100, 100, 100),
        figure_size: Tuple[int, int] = (12, 9),
        trail_length: int = 0,
    ):
        """
        Initialize the 3D matplotlib renderer.
        
        Args:
            world_size: (width, height, depth) of the simulation world
            figure_size: Size of the matplotlib figure (width, height)
            trail_length: Number of previous positions to show as trails (0 = no trails)
        """
        self.world_size = world_size
        self.figure_size = figure_size
        self.trail_length = trail_length
        
        self.fig = None
        self.ax = None
        self.scatter = None
        self.quiver = None
        self.trails = {}
        
    def setup(self):
        """Initialize the matplotlib figure and axes."""
        self.fig = plt.figure(figsize=self.figure_size)
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Set axis limits
        self.ax.set_xlim(0, self.world_size[0])
        self.ax.set_ylim(0, self.world_size[1])
        self.ax.set_zlim(0, self.world_size[2])
        
        # Set labels
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('3D Boids Simulation')
        
    def render_frame(
        self,
        positions: np.ndarray,
        velocities: Optional[np.ndarray] = None,
        colors: Optional[np.ndarray] = None,
        show_velocities: bool = False,
    ):
        """
        Render a single frame.
        
        Args:
            positions: (N, 3) array of boid positions
            velocities: (N, 3) array of boid velocities (optional)
            colors: (N,) or (N, 3/4) array of colors for each boid
            show_velocities: Whether to show velocity vectors
        """
        if self.ax is None:
            self.setup()
        
        # Clear previous frame
        self.ax.clear()
        
        # Set axis limits again
        self.ax.set_xlim(0, self.world_size[0])
        self.ax.set_ylim(0, self.world_size[1])
        self.ax.set_zlim(0, self.world_size[2])
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')
        self.ax.set_title('3D Boids Simulation')
        
        # Default colors if not provided
        if colors is None:
            colors = 'blue'
        
        # Plot positions
        self.scatter = self.ax.scatter(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            c=colors,
            s=50,
            alpha=0.8,
            edgecolors='black',
            linewidth=0.5,
        )
        
        # Draw velocity vectors if requested
        if show_velocities and velocities is not None:
            scale = np.linalg.norm(self.world_size) / 20
            self.quiver = self.ax.quiver(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                velocities[:, 0],
                velocities[:, 1],
                velocities[:, 2],
                length=scale,
                normalize=True,
                alpha=0.5,
                arrow_length_ratio=0.3,
            )
        
        # Draw trails if enabled
        if self.trail_length > 0 and velocities is not None:
            for i, pos in enumerate(positions):
                if i not in self.trails:
                    self.trails[i] = []
                
                self.trails[i].append(pos.copy())
                
                # Keep only last N positions
                if len(self.trails[i]) > self.trail_length:
                    self.trails[i].pop(0)
                
                # Draw trail
                if len(self.trails[i]) > 1:
                    trail = np.array(self.trails[i])
                    self.ax.plot(
                        trail[:, 0],
                        trail[:, 1],
                        trail[:, 2],
                        alpha=0.3,
                        linewidth=0.5,
                    )
        
        plt.pause(0.001)
    
    def animate(
        self,
        update_func: Callable,
        frames: int,
        interval: int = 50,
    ):
        """
        Create an animation.
        
        Args:
            update_func: Function that returns (positions, velocities, colors)
            frames: Number of frames to animate
            interval: Delay between frames in milliseconds
        """
        if self.ax is None:
            self.setup()
        
        def animate_frame(frame_num):
            positions, velocities, colors = update_func(frame_num)
            
            # Clear previous frame
            self.ax.clear()
            self.ax.set_xlim(0, self.world_size[0])
            self.ax.set_ylim(0, self.world_size[1])
            self.ax.set_zlim(0, self.world_size[2])
            self.ax.set_xlabel('X')
            self.ax.set_ylabel('Y')
            self.ax.set_zlabel('Z')
            self.ax.set_title(f'3D Boids Simulation (Frame {frame_num})')
            
            # Plot positions
            self.ax.scatter(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                c=colors if colors is not None else 'blue',
                s=50,
                alpha=0.8,
                edgecolors='black',
                linewidth=0.5,
            )
        
        anim = FuncAnimation(
            self.fig,
            animate_frame,
            frames=frames,
            interval=interval,
            repeat=True,
            repeat_delay=2000,
        )
        
        return anim
    
    def show(self):
        """Display the figure."""
        if self.fig is not None:
            plt.show()
    
    def save(self, filename: str):
        """Save the current figure."""
        if self.fig is not None:
            self.fig.savefig(filename, dpi=150)
    
    def close(self):
        """Close the figure."""
        if self.fig is not None:
            plt.close(self.fig)
