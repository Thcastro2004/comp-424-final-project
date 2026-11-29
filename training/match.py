"""Play version A against version B over many game pairs, in parallel, and report the Elo gap.

Each pair uses one start (obstacle cell + removed size, cycling through all 48) and one random
opening, and is played twice with the seats swapped. That cancels most of the luck of the start.

Examples (run from the repository root, with the project's Python 3.11):
  env/bin/python training/match.py --b agents/greedy_agent.py --pairs 100 --nodes 20000
  env/bin/python training/match.py --a training/versions/v2.py --b agents/student_agent.py --pairs 400
  env/bin/python training/match.py --a-weights '{"threat_open": 14}' --pairs 400
  env/bin/python training/match.py --b training/versions/v1.py --movetime 1.7 --workers 8 --pairs 50

Read the result: Elo +20 [+5, +35] means A is about 20 Elo stronger, and the true gap is very
likely between +5 and +35. If the interval contains 0, play more pairs before believing it.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gg

_ENGINES = None


def _init_worker(spec_a, spec_b):
    global _ENGINES
    _ENGINES = (gg.Engine.from_spec(spec_a), gg.Engine.from_spec(spec_b))


def _play(task):
    index, cell, removed, opening, seed = task
    score, games = gg.play_pair(*_ENGINES, cell, removed, opening, random.Random(seed))
    return index, cell, removed, len(opening), score, games


def make_tasks(pairs, seed, opening_min, opening_max):
    """Return one task per pair: the starts cycle through all 48 setups, the openings are random."""
    rng = random.Random(seed)
    tasks = []
    for i in range(pairs):
        cell, removed = gg.SETUPS[i % len(gg.SETUPS)]
        opening = gg.random_opening(cell, removed, rng.randint(opening_min, opening_max), rng)
        tasks.append((i, cell, removed, opening, rng.randrange(1 << 30)))
    return tasks


def run_match(engine_a, engine_b, pairs, workers, seed=1, opening=(2, 4), progress=True):
    """Play the match and return the list of finished pairs."""
    tasks = make_tasks(pairs, seed, *opening)
    done, start = [], time.time()
    with mp.get_context("fork").Pool(workers, _init_worker, (engine_a.spec(), engine_b.spec())) as pool:
        for result in pool.imap_unordered(_play, tasks):
            done.append(result)
            if progress and (len(done) % max(1, pairs // 20) == 0 or len(done) == pairs):
                mean, e, lo, hi, los = gg.pair_stats([r[4] for r in done])
                print(f"  {len(done):5d}/{pairs} pairs  score {mean:.3f}  Elo {e:+6.1f} [{lo:+.0f}, {hi:+.0f}]"
                      f"  LOS {los:.0%}  {time.time() - start:6.0f}s", flush=True)
    return done


def report(done, label_a, label_b):
    """Print W/D/L, Elo, and the score by seat, obstacle class and removed size. Returns a summary."""
    wins = draws = losses = 0
    by = defaultdict(lambda: [0.0, 0])
    reasons, plies, strikes, slowest = defaultdict(int), [], [0, 0], [0.0, 0.0]
    for _, cell, removed, _, score, games in done:
        for g in games:
            a = g["a_seat"]
            s = 1.0 if g["winner"] == a else 0.5 if g["winner"] == 0 else 0.0
            wins, draws, losses = wins + (s == 1), draws + (s == 0.5), losses + (s == 0)
            for key in (f"A as P{a}", f"obstacle {gg.setup_class(cell)}", f"removed {gg.SIZE_LETTER[removed]}"):
                by[key][0] += s
                by[key][1] += 1
            reasons[g["reason"]] += 1
            plies.append(g["plies"])
            strikes[0] += g["strikes"][a]
            strikes[1] += g["strikes"][3 - a]
            slowest[0] = max(slowest[0], g["slowest"][a])
            slowest[1] = max(slowest[1], g["slowest"][3 - a])
    mean, e, lo, hi, los = gg.pair_stats([r[4] for r in done])
    print(f"\n{label_a}  vs  {label_b}")
    print(f"  games {wins + draws + losses}: A won {wins}, drew {draws}, lost {losses}   score {mean:.3f}")
    print(f"  Elo {e:+.1f}  95% [{lo:+.1f}, {hi:+.1f}]   LOS {los:.1%}")
    print(f"  mean length {sum(plies) / len(plies):.1f} plies   endings {dict(reasons)}")
    print(f"  strikes A {strikes[0]} B {strikes[1]}   slowest move A {slowest[0]:.2f}s B {slowest[1]:.2f}s")
    for key in sorted(by):
        s, n = by[key]
        print(f"    {key:18s} {s / n:.3f}  ({n} games)")
    return dict(a=label_a, b=label_b, wins=wins, draws=draws, losses=losses, score=mean, elo=e,
                elo_low=lo, elo_high=hi, los=los, breakdown={k: v[0] / v[1] for k, v in by.items()},
                reasons=dict(reasons), strikes=strikes, slowest=slowest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default=gg.STUDENT, help="agent file of version A")
    parser.add_argument("--b", default=gg.STUDENT, help="agent file of version B")
    parser.add_argument("--a-weights", default="{}", help="JSON dict of weight overrides for A, or a .json file")
    parser.add_argument("--b-weights", default="{}", help="the same for B")
    parser.add_argument("--nodes", type=int, default=20000, help="nodes per move (default 20000)")
    parser.add_argument("--a-nodes", type=int, default=None, help="nodes per move for A only (e.g. to measure depth)")
    parser.add_argument("--b-nodes", type=int, default=None, help="nodes per move for B only")
    parser.add_argument("--movetime", type=float, default=None, help="seconds per move instead of nodes")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument("--opening", default="2-4", help="random plies before the agents play, e.g. 2-4")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=None, help="save the summary as JSON here")
    args = parser.parse_args()

    def weights(text):
        return json.load(open(text)) if text.endswith(".json") else json.loads(text)

    nodes = None if args.movetime else args.nodes
    lo, hi = (int(x) for x in args.opening.split("-"))
    a = gg.Engine(args.a, weights(args.a_weights), args.a_nodes or nodes, args.movetime)
    b = gg.Engine(args.b, weights(args.b_weights), args.b_nodes or nodes, args.movetime)
    label = lambda e: e.label + (f" {e.weights}" if e.weights else "") + (f" @{e.nodes}" if e.nodes != nodes else "")
    budget = f"{args.movetime}s/move" if args.movetime else f"{nodes} nodes/move"
    print(f"{label(a)} vs {label(b)}: {args.pairs} pairs, {budget}, {args.workers} workers, opening {args.opening}")
    if args.movetime and args.workers > os.cpu_count() // 2:
        print("  warning: timed games with many workers compete for the CPU; use --workers 8 or fewer")
    done = run_match(a, b, args.pairs, args.workers, args.seed, (lo, hi))
    summary = report(done, label(a), label(b))
    if args.out:
        summary.update(pairs=args.pairs, budget=budget, opening=args.opening, seed=args.seed)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
