"""Measure move ordering: how many nodes each version needs to finish a fixed depth.

At a fixed depth, alpha-beta finds the same score whatever the order of the moves; only the work
changes. So fewer nodes to reach depth D on the same positions means better ordering (or better
pruning). Run it before and after a change to the ordering, on the same positions.

The positions come from random games (fixed seed), from every setup, at several game stages.
Both versions must keep the hooks listed in gg.Engine (board, searcher).

Examples:
  env/bin/python training/bench.py --depth 5
  env/bin/python training/bench.py --depth 6 --a agents/student_agent.py --b training/versions/v1.py
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gg
import helpers


def positions(count, seed):
    """Return `count` (board, reserves, player, ply) positions where the game is not over and the
    player to move cannot win at once (those are found without a search)."""
    rng, found = random.Random(seed), []
    while len(found) < count:
        cell, removed = gg.SETUPS[len(found) % len(gg.SETUPS)]
        plies = rng.choice((2, 4, 6, 8, 12, 16, 20, 30))
        try:
            moves = gg.random_opening(cell, removed, plies, rng)
        except IndexError:
            continue
        board, reserves = gg.make_start(cell, removed)
        for i, (src, dest, size) in enumerate(moves):
            helpers.execute_move(board, reserves, 1 + i % 2, helpers.Move(src, dest, size))
        found.append((board, reserves, 1 + plies % 2, plies))
    return found


def bench(path, suite, depth):
    """Return (total nodes, total seconds, nodes per position) for one version."""
    engine = gg.Engine(path)
    total_nodes, total_time, per = 0, 0.0, []
    for board, reserves, player, ply in suite:
        agent = engine.new_agent()                         # fresh tables: positions are independent
        searcher = agent.searcher
        searcher.start_turn(ply, float("inf"))
        start = time.perf_counter()
        searcher.choose(agent.board.load(board, reserves), player - 1, max_depth=depth)
        total_time += time.perf_counter() - start
        total_nodes += searcher.nodes
        per.append(searcher.nodes)
    return total_nodes, total_time, per


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default=gg.STUDENT)
    parser.add_argument("--b", default=None, help="optional second version to compare")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--count", type=int, default=60, help="number of positions")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    suite = positions(args.count, args.seed)
    results = {}
    for path in filter(None, (args.a, args.b)):
        nodes, seconds, per = bench(path, suite, args.depth)
        results[path] = per
        print(f"{os.path.basename(path):28s} depth {args.depth}: {nodes:10d} nodes  {seconds:7.1f}s"
              f"  {nodes / seconds:8.0f} nodes/s  median {sorted(per)[len(per) // 2]} per position")
    if args.b:
        a, b = results[args.a], results[args.b]
        fewer = sum(x < y for x, y in zip(a, b))
        print(f"A needs {sum(a) / sum(b):.2f}x the nodes of B; fewer nodes on {fewer}/{len(a)} positions")


if __name__ == "__main__":
    main()
