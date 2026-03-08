#!/usr/bin/env python3
"""
Demo script showing quick usage examples of the boids simulation.
"""

import sys
from pathlib import Path
import numpy as np

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from src.swarm_sim.simulation.world import World
from src.swarm_sim.render import Matplotlib3DRenderer


def demo_quick_run():
    """Quick demo: Run simulation for just 50 steps with rendering."""
    print("\n" + "="*60)
    print("DEMO 1: Quick Simulation Run (50 steps)")
    print("="*60)
    
    world = World('configs/boids_3d.yaml')
    world.run(num_steps=50, render=True, render_interval=5)


def demo_no_render():
    """Demo: Run simulation without rendering for speed test."""
    print("\n" + "="*60)
    print("DEMO 2: Speed Test (1000 steps, no rendering)")
    print("="*60)
    
    world = World('configs/boids_3d.yaml')
    world.run(num_steps=1000, render=False)


def demo_custom_config():
    """Demo: Create a custom simulation with different parameters."""
    print("\n" + "="*60)
    print("DEMO 3: Custom Configuration (100 boids)")
    print("="*60)
    
    # Create a custom config dict
    config = {
        'seed': 42,
        'simulation': {
            'num_agents': 100,
            'dt': 0.02,
            'steps': 100,
        },
        'world': {
            'bounds': [100.0, 100.0, 100.0],
            'wrap': True,
        },
        'boids': {
            'vision_radius': 4.0,
            'separation_radius': 1.2,
            'max_speed': 3.0,
            'max_accel': 1.5,
            'weight_separation': 1.8,
            'weight_alignment': 1.0,
            'weight_cohesion': 0.9,
            'weight_noise': 0.05,
        },
        'render': {
            'backend': 'matplotlib',
            'fps': 30,
            'trail_length': 0,
        }
    }
    
    # Manually create world with custom config (without loading from file)
    np.random.seed(config['seed'])
    
    from src.swarm_sim.simulation.world import World
    world = World('configs/boids_3d.yaml')
    
    # Override number of agents
    world.num_agents = config['simulation']['num_agents']
    
    print(f"Running with {world.num_agents} custom boids...")
    world.run(num_steps=50, render=False)


def demo_manual_control():
    """Demo: Manual control of simulation stepping."""
    print("\n" + "="*60)
    print("DEMO 4: Manual Simulation Control (10 steps)")
    print("="*60)
    
    world = World('configs/boids_3d.yaml')
    world.setup_renderer()
    
    print("Stepping through simulation manually...")
    for step in range(10):
        world.step()
        
        if step % 5 == 0:
            avg_pos = np.mean(world.boids.positions, axis=0)
            avg_vel = np.mean(world.boids.velocities, axis=0)
            print(f"  Step {step}: Center at {avg_pos}, Avg velocity: {avg_vel}")
    
    world.print_statistics()


def demo_stats():
    """Demo: Show simulation statistics."""
    print("\n" + "="*60)
    print("DEMO 5: Simulation Statistics")
    print("="*60)
    
    world = World('configs/boids_3d.yaml')
    print(f"\nInitial state:")
    print(f"  Number of boids: {world.num_agents}")
    print(f"  World bounds: {world.world_bounds}")
    print(f"  Time step: {world.dt}")
    
    # Run a few steps
    world.run(num_steps=100, render=False, render_interval=1)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run demo simulations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py --demo 1
  python demo.py --all
  python demo.py --list
        """,
    )
    
    parser.add_argument(
        '--demo',
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help='Which demo to run (1-5)',
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all demos',
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available demos',
    )
    
    args = parser.parse_args()
    
    demos = {
        1: ('Quick Run (50 steps)', demo_quick_run),
        2: ('Speed Test (1000 steps, no render)', demo_no_render),
        3: ('Custom Configuration', demo_custom_config),
        4: ('Manual Control', demo_manual_control),
        5: ('Statistics Display', demo_stats),
    }
    
    if args.list:
        print("\nAvailable Demos:")
        for i, (name, _) in demos.items():
            print(f"  {i}: {name}")
        sys.exit(0)
    
    if args.all:
        for i in sorted(demos.keys()):
            try:
                demos[i][1]()
            except KeyboardInterrupt:
                print("\n\nDemo interrupted, moving to next...")
            except Exception as e:
                print(f"\nDemo {i} failed: {e}")
                import traceback
                traceback.print_exc()
    else:
        try:
            demos[args.demo][1]()
        except KeyboardInterrupt:
            print("\n\nDemo interrupted")
        except Exception as e:
            print(f"Demo failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*60)
    print("Done!")
    print("="*60)
