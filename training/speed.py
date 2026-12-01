"""Compare the speed of agent versions fairly on a busy machine: CPU time (not wall time), the
versions alternated over several rounds, the same positions and a fixed depth.

  env/bin/python training/speed.py training/core_agent.py training/versions/core0.py --depth 4
  env/bin/python training/speed.py A.py B.py --model trained   (all features + a pattern table)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import bench
import gg

TRAINED = {"line_1": 0.5, "multi_threat": 3, "large_top": 0.5, "control": 0.3, "large_control": 0.3,
           "gobbled": 0.5, "self_covered": 0.2, "hand_S": 0.3, "hand_M": 0.3, "hand_L": 0.3, "pinned": -0.5,
           "tempo": 0.5}


def run(path, suite, depth, model):
    weights = TRAINED if model == "trained" else {}
    table = np.random.default_rng(0).normal(0, 1, (3, 4096)) if model == "trained" else None
    nodes, cpu = 0, 0.0
    for board, reserves, player, ply in suite:
        agent = gg.Engine(path, weights).new_agent()
        if table is not None:
            agent.evaluator.set_patterns(table)
        searcher = agent.searcher
        searcher.start_turn(ply, float("inf"))
        start = time.process_time()
        searcher.choose(agent.board.load(board, reserves), player - 1, max_depth=depth)
        cpu += time.process_time() - start
        nodes += searcher.nodes
    return nodes, cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", choices=("default", "trained"), default="default")
    args = parser.parse_args()
    suite = bench.positions(args.count, 7)
    totals = {p: [0, 0.0] for p in args.paths}
    for _ in range(args.rounds):
        for path in args.paths:
            nodes, cpu = run(path, suite, args.depth, args.model)
            totals[path][0] += nodes
            totals[path][1] += cpu
    base = None
    for path, (nodes, cpu) in totals.items():
        base = base or cpu
        print(f"{os.path.basename(path):24s} {nodes // args.rounds:9d} nodes  {cpu / args.rounds:6.2f} s CPU"
              f"  {nodes / cpu:8.0f} nodes/s  time x{cpu / base:.2f}")


if __name__ == "__main__":
    main()
