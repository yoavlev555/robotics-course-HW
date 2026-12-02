"""Build the C-space and a PRM on a saved map, print statistics and save a figure.

Runs without ROS or the simulation, for trying parameters:
    python3 -m hw02_planner.offline_plan --map build/hw02/demo_map/raw_map_mixed.npz --seed 0
"""
import argparse
import time
from pathlib import Path

import numpy as np

from hw02_planner.cspace import build_cspace, is_free
from hw02_planner.grid import GridMap
from hw02_planner.plotting import save_planning_figure
from hw02_planner.prm import build_prm


def parse_args():
    parser = argparse.ArgumentParser(description='Offline C-space and PRM on a saved map')
    parser.add_argument('--map', required=True, help='npz file saved by read_map.py')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--k', type=int, default=15)
    parser.add_argument('--radius', type=float, default=1.5, help='max edge length [m]')
    # initial values of /hw02/start and /hw02/goal; the node reads the real ones from the topics
    parser.add_argument('--start', type=float, nargs=2, default=(1.0, 3.0))
    parser.add_argument('--goal', type=float, nargs=2, default=(7.0, 3.0))
    parser.add_argument('--out', default=None, help='output png, default is next to the map')
    return parser.parse_args()


def main():
    args = parse_args()
    raw = GridMap.from_npz(args.map)
    cspace = build_cspace(raw)

    t0 = time.perf_counter()
    roadmap = build_prm(cspace, args.samples, args.k, args.radius, np.random.default_rng(args.seed))
    elapsed = time.perf_counter() - t0

    name = Path(args.map).stem
    print(f'map: {name}  seed={args.seed}  samples={args.samples}  k={args.k}  radius={args.radius}')
    print(f'nodes={len(roadmap.nodes)}  edges={len(roadmap.edges)}  '
          f'attempts={roadmap.attempts}  time={elapsed:.2f}s')
    print(f'start free: {bool(is_free(cspace, *args.start))}  '
          f'goal free: {bool(is_free(cspace, *args.goal))}')

    out = Path(args.out) if args.out else Path(args.map).with_name(f'{name}_seed{args.seed}.png')
    save_planning_figure(out, raw, cspace, roadmap, args.start, args.goal,
                         title=f'{name}, seed {args.seed}')
    print(f'figure: {out}')


if __name__ == '__main__':
    main()