"""Plan on a saved map without ROS, print statistics and save a figure.

    python3 -m hw02_planner.offline_plan --map build/hw02/demo_map/raw_map_mixed.npz --seed 0
"""
import argparse
from pathlib import Path

from hw02_planner.cspace import build_cspace
from hw02_planner.grid import GridMap
from hw02_planner.planner import plan_route
from hw02_planner.plotting import save_planning_figure


def parse_args():
    parser = argparse.ArgumentParser(description='Offline C-space, PRM and A* on a saved map')
    parser.add_argument('--map', required=True, help='npz file saved by read_map.py')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--k', type=int, default=15)
    parser.add_argument('--radius', type=float, default=1.5, help='max edge length [m]')
    parser.add_argument('--tries', type=int, default=3)
    # initial values of /hw02/start and /hw02/goal; the node reads the real ones from the topics
    parser.add_argument('--start', type=float, nargs=2, default=(1.0, 3.0))
    parser.add_argument('--goal', type=float, nargs=2, default=(7.0, 3.0))
    parser.add_argument('--out', default=None, help='output png, default is next to the map')
    return parser.parse_args()


def main():
    args = parse_args()
    raw = GridMap.from_npz(args.map)
    cspace = build_cspace(raw)
    plan = plan_route(cspace, args.start, args.goal, args.seed,
                      args.samples, args.k, args.radius, args.tries)

    name = Path(args.map).stem
    print(f'map: {name}  seed={args.seed}  samples={args.samples}  k={args.k}  '
          f'radius={args.radius}  max_tries={args.tries}')
    print(plan.message)
    if plan.roadmap is not None:
        print(f'tries={plan.tries}  nodes={len(plan.roadmap.nodes)}  edges={len(plan.roadmap.edges)}  '
              f'time={plan.planning_time:.2f}s')
    if plan.found:
        print(f'waypoints={len(plan.route)}  length={plan.length:.2f} m')

    if plan.roadmap is not None:
        out = Path(args.out) if args.out else Path(args.map).with_name(f'{name}_seed{args.seed}.png')
        save_planning_figure(out, raw, cspace, plan.roadmap, args.start, args.goal,
                             route=plan.route, title=f'{name}, seed {args.seed}: {plan.message}')
        print(f'figure: {out}')


if __name__ == '__main__':
    main()