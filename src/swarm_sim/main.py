"""Main entry point for the swarm simulation."""

import argparse
from pathlib import Path
from .simulation.world import World


def main():
    """Main function to run the simulation."""
    parser = argparse.ArgumentParser(
        description="3D Boids Swarm Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m swarm_sim.main
  python -m swarm_sim.main --config configs/boids_3d.yaml --steps 1000 --no-render
  python -m swarm_sim.main --render-interval 5
        """,
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/boids_3d.yaml',
        help='Path to configuration file',
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=None,
        help='Number of simulation steps (overrides config)',
    )
    parser.add_argument(
        '--no-render',
        action='store_true',
        help='Run simulation without rendering',
    )
    parser.add_argument(
        '--render-interval',
        type=int,
        default=1,
        help='Render every N steps',
    )
    
    args = parser.parse_args()
    
    # Create and run simulation
    world = World(args.config)
    world.run(
        num_steps=args.steps,
        render=not args.no_render,
        render_interval=args.render_interval,
    )


if __name__ == '__main__':
    main()
