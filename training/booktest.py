"""Real-clock matches under tournament conditions, with timing and memory of one agent (Nov 30).

  env/bin/python training/booktest.py AGENT --opponents shallow_agent v1_agent ... --games 100 --label new

Every game is played by the official referee (world.World) with both agents in their own sandboxed
process (runners.SubprocessRunner: the 2 s clock, 500 MB memory cap, strikes), exactly like the
tournament and `simulator.py --strict`. Game i of each opponent uses setup SETUPS[(i // 2) % 48]
(16 obstacle cells x 3 removed sizes, a fixed seed per setup) with AGENT in seat 1 + i % 2, so
every variant tested with the same --games meets the same starting boards in the same seats.

Each game appends one line to training/results/booktest/<label>.jsonl: the result, AGENT's time
for every one of its moves, its peak memory (max RSS of its process) and the opponent's.
Games already in the file are skipped, so a stopped run resumes.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one numpy thread per agent process, as in gg.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from constants import ALLOW_MOVES, WIN_LENGTH, BOARD_SIZE, NUM_SIZES
from runners import SubprocessRunner
from simulator import find_seed
from world import World

OUT = os.path.join(ROOT, "training", "results", "booktest")
SETUPS = [((cell // BOARD_SIZE, cell % BOARD_SIZE), removed)
          for cell in range(BOARD_SIZE * BOARD_SIZE) for removed in range(NUM_SIZES)]
SEEDS = {setup: find_seed(0, setup[0], setup[1]) for setup in SETUPS}


def spec(name):
    """A registry name (shallow_agent) or a path; bare names of files in agents/ stay registry names."""
    return os.path.abspath(name) if name.endswith(".py") else name


def play(me, opp, index):
    setup = SETUPS[(index // 2) % len(SETUPS)]
    seat = 1 + index % 2
    runners = {seat: SubprocessRunner(spec(me)), 3 - seat: SubprocessRunner(spec(opp))}
    world = World(SEEDS[setup], runners[1], runners[2], allow_moves=ALLOW_MOVES, win_length=WIN_LENGTH)
    rec = world.play().to_dict()
    mine = [m for m in rec["moves"] if m.get("player") == seat and "agent_time" in m]
    # Optional per-move search info the agent printed ("D ply depth nodes score practical mistakes"),
    # read back from its sandbox log; every agent's log file is then deleted.
    search = []
    for s, log in rec["log_paths"].items():
        if not log or not os.path.exists(log):
            continue
        if s == str(seat):
            for line in open(log, errors="replace"):
                if line.startswith("D "):
                    ply, depth, nodes, score, practical, mistakes = line.split()[1:7]
                    search.append([int(ply), int(depth), int(nodes), float(score), int(practical), int(mistakes)])
        os.remove(log)
    return dict(search=search,opp=opp, index=index, obstacle=list(setup[0]), removed=setup[1], seat=seat,
                winner=rec["winner"], reason=rec["reason"], plies=rec["plies"],
                times=[round(m["agent_time"], 4) for m in mine],
                flags=[f for m in mine for f in m.get("flags", [])],
                strikes=rec["strikes"][str(seat)], opp_strikes=rec["strikes"][str(3 - seat)],
                rss=rec["max_rss_mb"][str(seat)], opp_rss=rec["max_rss_mb"][str(3 - seat)],
                load_error=rec["load_error"], forfeit=rec["forfeit_detail"], duration=rec["duration_s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent")
    ap.add_argument("--opponents", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, args.label + ".jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["opp"], r["index"]))
    tasks = [(opp, i) for i in range(args.games) for opp in args.opponents if (opp, i) not in done]
    print(f"{args.label}: {len(tasks)} games to play ({len(done)} done), {args.workers} workers -> {path}", flush=True)
    lock, t0, n = threading.Lock(), time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool, open(path, "a") as f:
        futures = [pool.submit(play, args.agent, opp, i) for opp, i in tasks]
        for fut in as_completed(futures):
            r = fut.result()
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()
                n += 1
                if n % 10 == 0 or n == len(tasks):
                    print(f"  {n}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    print(f"{args.label}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
