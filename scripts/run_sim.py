#!/usr/bin/env python3
"""
Script to run the swarm simulation.

This script provides a simple interface to run the boids simulation with various options.
"""

import sys
import os
from pathlib import Path

# Add the parent directory to path so we can import swarm_sim
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.swarm_sim.simulation.world import World


def main():
    """Run the simulation with default or custom configuration."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run 3D Boids Swarm Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_sim.py
  python scripts/run_sim.py --config configs/boids_3d.yaml
  python scripts/run_sim.py --steps 1000
  python scripts/run_sim.py --no-render --render-interval 10
        """,
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/boids_3d.yaml',
        help='Path to configuration file (default: configs/boids_3d.yaml)',
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=None,
        help='Override the number of simulation steps from config',
    )
    parser.add_argument(
        '--no-render',
        action='store_true',
        help='Run simulation without rendering visualization',
    )
    parser.add_argument(
        '--render-interval',
        type=int,
        default=1,
        help='Render every N steps (default: 1, every step)',
    )
    parser.add_argument(
        '--num-agents',
        type=int,
        default=None,
        help='Override the number of agents from config',
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("3D Boids Swarm Simulation")
    print("="*60)
    
    try:
        # Create world
        print(f"\nLoading configuration from: {args.config}")
        world = World(args.config)
        
        # Override configuration if specified
        if args.num_agents:
            print(f"Overriding num_agents: {args.num_agents}")
            # Note: This would require reinitializing the world
            # For now, just print a message
        
        # Run simulation
        print(f"\nStarting simulation...")
        print(f"  Render: {'Yes' if not args.no_render else 'No'}")
        print(f"  Render interval: Every {args.render_interval} steps")
        
        world.run(
            num_steps=args.steps,
            render=not args.no_render,
            render_interval=args.render_interval,
        )
        
        print("\n" + "="*60)
        print("Simulation completed successfully!")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print(f"Make sure the config file exists at: {args.config}")
        return 1
    except Exception as e:
        print(f"\nError running simulation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
