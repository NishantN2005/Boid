#!/usr/bin/env python3
"""
Quick test script to verify the simulation works.
"""

import sys
from pathlib import Path

# Add the project to path
sys.path.insert(0, str(Path(__file__).parent))

from src.swarm_sim.simulation.world import World


def test_world_creation():
    """Test that the world can be created and simulated."""
    print("Testing world creation...")
    
    try:
        world = World('configs/boids_3d.yaml')
        print(f"✓ World created with {world.num_agents} boids")
        print(f"✓ World bounds: {world.world_bounds}")
        print(f"✓ Timestep: {world.dt}")
        return True
    except Exception as e:
        print(f"✗ Failed to create world: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_simulation_step():
    """Test that a simulation step works."""
    print("\nTesting simulation step...")
    
    try:
        world = World('configs/boids_3d.yaml')
        
        # Run a few steps
        for _ in range(5):
            world.step()
        
        print(f"✓ Simulation ran {world.step_count} steps")
        print(f"✓ Simulation time: {world.time:.4f}s")
        print(f"✓ Average frame time: {1000*sum(world.frame_times)/len(world.frame_times):.2f}ms")
        return True
    except Exception as e:
        print(f"✗ Failed to run simulation: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_renderer_setup():
    """Test that the renderer can be initialized."""
    print("\nTesting renderer setup...")
    
    try:
        world = World('configs/boids_3d.yaml')
        world.setup_renderer()
        print(f"✓ Renderer created: {type(world.renderer).__name__}")
        return True
    except Exception as e:
        print(f"✗ Failed to setup renderer: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("="*60)
    print("Boids Simulation System Test")
    print("="*60)
    
    results = [
        test_world_creation(),
        test_simulation_step(),
        test_renderer_setup(),
    ]
    
    print("\n" + "="*60)
    if all(results):
        print(f"All tests passed! ({sum(results)}/{len(results)})")
    else:
        print(f"Some tests failed: ({sum(results)}/{len(results)})")
    print("="*60)
