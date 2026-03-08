"""
Example demonstrating the 3D renderers for boids simulation.

This shows how to use both matplotlib and Vispy renderers.
"""

import numpy as np
from src.swarm_sim.render import Matplotlib3DRenderer, RendererFactory


def example_matplotlib_static():
    """Example: Static frame rendering with matplotlib."""
    print("Example 1: Static frame rendering")
    
    # Create some sample boid data
    num_boids = 100
    positions = np.random.rand(num_boids, 3) * 100
    velocities = (np.random.rand(num_boids, 3) - 0.5) * 20
    
    # Create renderer
    renderer = Matplotlib3DRenderer(
        world_size=(100, 100, 100),
        trail_length=0,  # No trails for this example
    )
    
    # Render a frame
    renderer.render_frame(
        positions=positions,
        velocities=velocities,
        show_velocities=True,
    )
    renderer.show()


def example_matplotlib_animation():
    """Example: Animated rendering with matplotlib."""
    print("Example 2: Animated rendering")
    
    num_boids = 50
    world_size = (100, 100, 100)
    
    # Create renderer
    renderer = Matplotlib3DRenderer(
        world_size=world_size,
        trail_length=5,  # Show trails
    )
    
    def update_frame(frame_num):
        """Generate frame data."""
        # Simple circular motion
        positions = 50 + 30 * np.array([
            np.cos(frame_num * 0.1 + i * 2 * np.pi / num_boids),
            np.sin(frame_num * 0.1 + i * 2 * np.pi / num_boids),
            np.sin(frame_num * 0.05 + i * np.pi / num_boids),
        ]).T
        
        # Velocities
        velocities = np.array([
            -3 * np.sin(frame_num * 0.1 + i * 2 * np.pi / num_boids),
            3 * np.cos(frame_num * 0.1 + i * 2 * np.pi / num_boids),
            1.5 * np.cos(frame_num * 0.05 + i * np.pi / num_boids),
        ]).T
        
        # Color by speed
        speeds = np.linalg.norm(velocities, axis=1)
        colors = plt.cm.viridis(speeds / speeds.max())
        
        return positions, velocities, colors
    
    # Create animation
    anim = renderer.animate(
        update_func=update_frame,
        frames=200,
        interval=50,
    )
    renderer.show()


def example_vispy_performance():
    """Example: High-performance rendering with Vispy."""
    print("Example 3: High-performance Vispy rendering")
    
    try:
        from src.swarm_sim.render import Vispy3DRenderer
        
        num_boids = 10000  # Much larger than matplotlib can handle smoothly
        world_size = (100, 100, 100)
        
        # Create renderer
        renderer = Vispy3DRenderer(
            world_size=world_size,
            window_size=(1200, 900),
            show_axes=True,
        )
        
        # Generate initial positions and velocities
        positions = np.random.rand(num_boids, 3) * 100
        velocities = (np.random.rand(num_boids, 3) - 0.5) * 20
        
        # Render
        renderer.render_frame(
            positions=positions,
            velocities=velocities,
            size=5.0,
        )
        
        print(f"Rendering {num_boids} boids with Vispy")
        renderer.show()
        
    except ImportError:
        print("Vispy not installed. Install with: pip install vispy")


def example_factory():
    """Example: Using the RendererFactory for automatic selection."""
    print("Example 4: Automatic renderer selection")
    
    from src.swarm_sim.render import RendererFactory
    
    # Small swarm - will use matplotlib
    small_swarm = RendererFactory.create(num_boids=100)
    print(f"Small swarm renderer: {type(small_swarm).__name__}")
    
    # Large swarm - will use Vispy if available
    large_swarm = RendererFactory.create(num_boids=5000)
    print(f"Large swarm renderer: {type(large_swarm).__name__}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Uncomment the example you want to run:
    
    # example_matplotlib_static()
    # example_matplotlib_animation()
    example_factory()
    # example_vispy_performance()
