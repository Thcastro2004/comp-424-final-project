"""Play one agent file against the baseline pool from natural starts and report W/D/L per opponent.

  env/bin/python training/pool.py training/versions/draw-aware.py --movetime 0.5 --workers 30
  env/bin/python training/pool.py agents/student_agent.py --opponents v1_agent sloppy_agent --setups 48

Every game starts from an untouched board (as in the tournament): the setups cycle over the 48
obstacle cells x removed sizes, each played with the agent in both seats. Every agent, the
opponents included, gets `movetime` seconds per move (default: the real 2 s clock with the
agents' own safety margin). Results are appended to training/results/pool/<label>.jsonl.
"""
import argparse, json, multiprocessing as mp, os, random, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gg

OPPONENTS = ["greedy_agent", "shallow_agent", "sloppy_agent", "v1_agent", "nn_spsa_agent"]


def opponent_path(name):
    path = os.path.join(gg.ROOT, "agents", name + ".py")
    return path if os.path.exists(path) else name


def _play(task):
    me, opp, cell, removed, seat, movetime, seed, style = task
    a = gg.Engine(me, movetime=movetime, style=style)
    b = gg.Engine(opponent_path(opp), movetime=movetime)
    first, second = (a, b) if seat == 1 else (b, a)
    g = gg.play_game(first, second, cell, removed, (), random.Random(seed))
    g.pop("samples", None)
    return dict(opp=opp, cell=cell, removed=removed, seat=seat, winner=g["winner"], reason=g["reason"],
                plies=g["plies"], strikes=g["strikes"][seat], slowest=g["slowest"][seat])


def summarize(results):
    by = defaultdict(lambda: defaultdict(int))
    for r in results:
        o = by[r["opp"]]
        res = "W" if r["winner"] == r["seat"] else "D" if r["winner"] == 0 else "L"
        o[res] += 1
        o["SML"[r["removed"]] + res] += 1
        o["strikes"] += r["strikes"]
    total = defaultdict(int)
    for opp in sorted(by):
        o = by[opp]
        n = o["W"] + o["D"] + o["L"]
        for k in "WDL":
            total[k] += o[k]
        sizes = "  ".join(f"{s}: {o[s + 'W']}-{o[s + 'D']}-{o[s + 'L']}" for s in "SML")
        print(f"  {opp:15s} {n:3d}  W {o['W']:3d} D {o['D']:3d} L {o['L']:3d}  pts {(o['W'] + o['D'] / 2) / n:.3f}"
              f"   {sizes}   strikes {o['strikes']}")
    n = sum(total.values())
    print(f"  {'TOTAL':15s} {n:3d}  W {total['W']:3d} D {total['D']:3d} L {total['L']:3d}  pts "
          f"{(total['W'] + total['D'] / 2) / max(n, 1):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent")
    ap.add_argument("--opponents", nargs="+", default=OPPONENTS)
    ap.add_argument("--movetime", type=float, default=None)
    ap.add_argument("--setups", type=int, default=48, help="how many of the 48 setups (spread out)")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--label", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--style", default="{}", help="JSON style overrides for the agent")
    args = ap.parse_args()
    me = os.path.abspath(args.agent)
    step = max(1, len(gg.SETUPS) // args.setups)
    setups = gg.SETUPS[::step][:args.setups]
    rng = random.Random(args.seed)
    style = json.loads(args.style)
    tasks = [(me, opp, cell, removed, seat, args.movetime, rng.randrange(1 << 30), style)
             for opp in args.opponents for cell, removed in setups for seat in (1, 2)]
    rng.shuffle(tasks)
    label = args.label or os.path.splitext(os.path.basename(me))[0]
    out = os.path.join(gg.ROOT, "training", "results", "pool", f"{label}-{time.strftime('%m%d-%H%M%S')}.jsonl")
    print(f"{label}: {len(tasks)} games, movetime {args.movetime}, {args.workers} workers -> {out}", flush=True)
    t0, results = time.time(), []
    with mp.get_context("fork").Pool(args.workers) as pool, open(out, "w") as f:
        for r in pool.imap_unordered(_play, tasks):
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(results) % 25 == 0:
                print(f"  {len(results)}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    print(f"\n{label} ({time.time() - t0:.0f}s)")
    summarize(results)


if __name__ == "__main__":
    main()
