"""World simulation module for managing the boids simulation."""

import numpy as np
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import time

from ..behaviors.boids import Boids
from .boundary import WrappingBoundary, BouncingBoundary
from .integrator import EulerIntegrator, SemiImplicitEulerIntegrator
from ..neighbors.brute_force import BruteForceNeighbors


class World:
    """
    Main simulation world that manages boids, physics, and rendering.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the simulation world.
        
        Args:
            config_path: Path to the YAML configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Unpack configuration
        sim_config = self.config.get('simulation', {})
        world_config = self.config.get('world', {})
        boid_config = self.config.get('boids', {})
        render_config = self.config.get('render', {})
        
        self.num_agents = sim_config.get('num_agents', 100)
        self.dt = sim_config.get('dt', 0.02)
        self.max_steps = sim_config.get('steps', 5000)
        self.world_bounds = np.array(world_config.get('bounds', [100.0, 100.0, 100.0]))
        
        self.step_count = 0
        self.time = 0.0
        
        # Set random seed if specified
        seed = self.config.get('seed')
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize boids
        positions = np.random.rand(self.num_agents, 3) * self.world_bounds
        velocities = (np.random.rand(self.num_agents, 3) - 0.5) * 2 * boid_config.get('max_speed', 3.0)
        
        self.boids = Boids(positions, velocities, boid_config)
        
        # Initialize boundary condition
        boundary_type = world_config.get('wrap', True)
        if boundary_type:
            self.boundary = WrappingBoundary()
        else:
            self.boundary = BouncingBoundary(damping=0.9)
        
        # Initialize integrator
        self.integrator = SemiImplicitEulerIntegrator()
        
        # Initialize neighbor search
        self.neighbor_search = BruteForceNeighbors()
        
        # Rendering configuration
        self.render_backend = render_config.get('backend', 'matplotlib')
        self.render_fps = render_config.get('fps', 30)
        self.trail_length = render_config.get('trail_length', 0)
        
        self.renderer = None
        self.frame_times = []
        
        print(f"World initialized with {self.num_agents} boids")
        print(f"World bounds: {self.world_bounds}")
        print(f"Time step: {self.dt}")
    
    @staticmethod
    def _load_config(config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def step(self):
        """Execute one simulation step."""
        start_time = time.time()
        
        # Find neighbors
        neighbors = self.neighbor_search.find_neighbors(
            self.boids.positions,
            self.boids.vision_radius,
        )
        
        # Update boid behavior
        self.boids.update(self.dt, neighbors=neighbors)
        
        # Apply boundary conditions
        if isinstance(self.boundary, WrappingBoundary):
            self.boids.positions = self.boundary.apply(
                self.boids.positions,
                self.world_bounds,
            )
        else:
            self.boids.positions, self.boids.velocities = self.boundary.apply(
                self.boids.positions,
                self.boids.velocities,
                self.world_bounds,
            )
        
        self.step_count += 1
        self.time += self.dt
        
        # Track frame time
        frame_time = time.time() - start_time
        self.frame_times.append(frame_time)
    
    def setup_renderer(self):
        """Initialize the renderer."""
        if self.render_backend == 'matplotlib':
            from ..render import Matplotlib3DRenderer
            self.renderer = Matplotlib3DRenderer(
                world_size=tuple(self.world_bounds),
                trail_length=self.trail_length,
            )
        else:
            try:
                from ..render import RendererFactory
                self.renderer = RendererFactory.create(
                    num_boids=self.num_agents,
                    world_size=tuple(self.world_bounds),
                    prefer_vispy=(self.render_backend == 'vispy'),
                )
            except ImportError:
                from ..render import Matplotlib3DRenderer
                self.renderer = Matplotlib3DRenderer(
                    world_size=tuple(self.world_bounds),
                    trail_length=self.trail_length,
                )
        
        print(f"Renderer initialized: {type(self.renderer).__name__}")
    
    def render_frame(self):
        """Render the current simulation state."""
        if self.renderer is None:
            self.setup_renderer()
        
        # Compute colors based on speed
        speeds = np.linalg.norm(self.boids.velocities, axis=1)
        max_speed = np.max(speeds) + 1e-6
        colors = plt.cm.viridis(speeds / max_speed)
        
        self.renderer.render_frame(
            positions=self.boids.positions,
            velocities=self.boids.velocities,
            colors=colors,
        )
    
    def run(self, num_steps: Optional[int] = None, render: bool = True, render_interval: int = 1):
        """
        Run the simulation for a specified number of steps.
        
        Args:
            num_steps: Number of steps to run (uses config max_steps if None)
            render: Whether to render frames
            render_interval: Render every N steps
        """
        if num_steps is None:
            num_steps = self.max_steps
        
        if render:
            self.setup_renderer()
        
        print(f"\nStarting simulation for {num_steps} steps...")
        
        try:
            for step in range(num_steps):
                self.step()
                
                if render and step % render_interval == 0:
                    self.render_frame()
                
                if (step + 1) % max(1, num_steps // 10) == 0:
                    avg_frame_time = np.mean(self.frame_times[-100:])
                    fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
                    print(f"  Step {step + 1}/{num_steps} | "
                          f"Time: {self.time:.2f} | "
                          f"FPS: {fps:.1f} | "
                          f"Avg Frame: {avg_frame_time*1000:.2f}ms")
        
        except KeyboardInterrupt:
            print("\nSimulation interrupted by user")
        
        self.print_statistics()
        
        if render and self.renderer is not None:
            self.renderer.show()
    
    def print_statistics(self):
        """Print simulation statistics."""
        if len(self.frame_times) == 0:
            return
        
        print("\n" + "="*50)
        print("Simulation Statistics:")
        print("="*50)
        print(f"Total steps: {self.step_count}")
        print(f"Total simulation time: {self.time:.2f}s")
        print(f"Average frame time: {np.mean(self.frame_times)*1000:.2f}ms")
        print(f"Min frame time: {np.min(self.frame_times)*1000:.2f}ms")
        print(f"Max frame time: {np.max(self.frame_times)*1000:.2f}ms")
        print(f"Average FPS: {1.0/np.mean(self.frame_times):.1f}")
        print("="*50)
    
    def reset(self):
        """Reset the simulation."""
        positions = np.random.rand(self.num_agents, 3) * self.world_bounds
        velocities = (np.random.rand(self.num_agents, 3) - 0.5) * 2 * self.boids.max_speed
        
        self.boids.positions = positions
        self.boids.velocities = velocities
        
        self.step_count = 0
        self.time = 0.0
        self.frame_times = []
        
        print("Simulation reset")


# Helper import for rendering
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
