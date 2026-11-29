"""Checkpoint test: agents/student_agent.py against the baselines in agents/, on the real 2 s clock.

  env/bin/python training/milestone.py [--pairs 12] [--workers 16] [--opponents greedy_agent v1_agent ...]

Every game goes through simulator.py --strict (each agent in its own process with the tournament
limits), as seat-swapped pairs on the same setup. The setups cycle through the 3 removed sizes and
4 obstacle cells (corner, edge, centre, edge), so 12 pairs cover each removed size 4 times.
Games are appended to training/results/milestone/<timestamp>.jsonl and a summary is printed.
"""
import argparse, json, os, subprocess, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = ["0,0", "0,1", "1,1", "1,0"]
SIZES = ["S", "M", "L"]
OPPONENTS = ["greedy_agent", "v1_agent", "sloppy_agent", "shallow_agent", "nn_spsa_agent", "spsa1_agent"]


def play(job):
    me, opp, k, out = job
    cmd = [os.path.join(ROOT, "env", "bin", "python"), "simulator.py", "--player_1", me, "--player_2", opp,
           "--autoplay", "--autoplay_runs", "2", "--strict", "--quiet", "--seed", str(1000 + 97 * k),
           "--obstacle", CELLS[k % 4], "--removed", SIZES[k % 3], "--json", out]
    subprocess.run(cmd, cwd=ROOT, capture_output=True)
    return opp, k


def summary(path, me):
    res = defaultdict(lambda: defaultdict(int))
    for line in open(path):
        g = json.loads(line)
        seat = 1 if g["players"]["1"]["agent"] == me else 2
        opp = g["players"][str(3 - seat)]["agent"]
        r = res[opp]
        r["games"] += 1
        r["win" if g["winner"] == seat else "draw" if g["winner"] == 0 else "loss"] += 1
        r["strikes"] += g["strikes"][str(seat)]
        r["max_t"] = max(r["max_t"], g["time"][str(seat)]["max"])
        if g["winner"] not in (0, None) and g["reason"] not in ("line", "revealed", "no_moves", "exhausted"):
            r["forfeits"] += 1
        size = "SML"[g["removed_size"]] if isinstance(g["removed_size"], int) and g["removed_size"] < 3 else str(g["removed_size"])
        r[f"{size}:{'W' if g['winner'] == seat else 'D' if g['winner'] == 0 else 'L'}"] += 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--me", default="student_agent")
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--opponents", nargs="+", default=OPPONENTS)
    args = ap.parse_args()
    out = os.path.join(ROOT, "training", "results", "milestone", time.strftime("%Y%m%d-%H%M%S") + ".jsonl")
    jobs = [(args.me, o, k, out) for k in range(args.pairs) for o in args.opponents]
    print(f"{len(jobs) * 2} games, {args.workers} at a time -> {out}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (opp, k) in enumerate(pool.map(play, jobs), 1):
            print(f"  [{n}/{len(jobs)}] pair {k} vs {opp} done ({time.time() - t0:.0f} s)", flush=True)
    print(f"\n{args.me}: results per opponent (wins/draws/losses, then per removed size)")
    for opp, r in sorted(summary(out, args.me).items()):
        sizes = "  ".join(f"{s}: {r[s + ':W']}-{r[s + ':D']}-{r[s + ':L']}" for s in "SML")
        print(f"  {opp:15s} {r['games']:3d} games  W {r['win']:3d}  D {r['draw']:3d}  L {r['loss']:3d}   "
              f"{sizes}   strikes {r['strikes']}  max step {r['max_t']:.2f} s")


if __name__ == "__main__":
    main()
