"""Build the opening book of the student agent (training/results/book/).

  env/bin/python training/book.py deep  --agent AGENT --first 2 --second 3 --movetime 4
  env/bin/python training/book.py trial --agent AGENT --plies 0 1 --candidates 4 --movetime 0.5
  env/bin/python training/book.py write

deep   Search every position the agent can meet in the opening for `movetime` seconds (a game
       gives 1.7). As player 1 we play the book move and the opponent any move; as player 2 the
       opponent plays any move first. --first / --second: the last ply searched in each seat
       (player 1 moves at even plies, player 2 at odd ones). Positions are stored up to symmetry
       (Book.canonical), so the 16 obstacle cells and 8 symmetries need 9 start positions.
       Each entry keeps the best move and the scores of the next best moves (from a 2-ply
       ranking, scored at the final depth minus one) as candidates for the trials.
       -> deep.json: key -> {move, score, depth, ply, line, top}.
trial  For the entries at the given plies, play out the best `candidates` moves (those within
       --margin of the best score): the ordinary agent (book off) plays on against each pool
       opponent from that position, seen through --syms symmetries (the same position from
       another obstacle cell, so the searches order their moves differently and the games
       differ). Ply 0 is our first move as player 1; at ply 1 only the positions the pool
       opponents (and our own agent) actually reach with their first move are tried.
       -> trial.jsonl, one line per game.
write  Choose each entry's move: the deep move, unless a trial candidate scored clearly more
       points over the same number of games without losing more; -> book.txt (for
       patches/book.py) and a summary.
"""
import argparse, json, math, multiprocessing as mp, os, random, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gg, helpers
from constants import *

OUT = os.environ.get("BOOK_DIR", os.path.join(gg.ROOT, "training", "results", "book"))
CLASSES = [(0, 0), (0, 1), (1, 1)]           # corner, edge, centre obstacle
POOL = ["shallow_agent", "sloppy_agent", "v1_agent", "nn_spsa_agent"]

_MOD = {}


def mod(path):
    if path not in _MOD:
        _MOD[path] = gg.load_version(path)
    return _MOD[path]


STYLE = {}                                   # style overrides for our agent (--style)


def new_agent(path, movetime):
    agent = gg.agent_class(mod(path))()
    if STYLE:
        agent.set_style(STYLE)
    agent.margin = STEP_TIME_LIMIT - movetime
    agent.use_book = False
    return agent


def replay(agent, cell, removed, line):
    """Return (board, reserves, state) after the moves of `line` (game-format tuples)."""
    board, reserves = gg.make_start(cell, removed)
    for i, m in enumerate(line):
        helpers.execute_move(board, reserves, 1 + i % 2, helpers.Move(*m))
    return board, reserves, agent.board.load(board, reserves)


def keystr(key):
    return ".".join(map(str, key))


def canon(agent, state, p):
    return agent.book.canonical(state, p, agent.board.obstacle, agent.board.totals)


def to_canon(agent, t, move):
    src, dest, size = move
    return (agent.book.map(t, src) if src else 0, agent.book.map(t, dest), size)


def from_canon(agent, t, move):
    inverse = sys.modules[type(agent).__module__].INVERSE[t]
    return to_canon(agent, inverse, move)


def cell_of(bit):
    return divmod(bit.bit_length() - 1, BOARD_SIZE)


def game_move(m):
    src, dest, size = m
    return (cell_of(src) if src else None, cell_of(dest), size)


# ------------------------------------------------------------------------------- deep

def multipv(agent, state, p, game_ply, movetime, top):
    """Search for `movetime` seconds: 60% for the best move, the rest to score up to `top` - 1
    others at the final depth minus one. Returns (best, score, depth, [(score, move)])."""
    module = sys.modules[type(agent).__module__]
    s, board = agent.searcher, agent.board
    s.seen, s.practical_play, s.traps = {(state, p)}, False, False
    t0 = time.perf_counter()
    s.start_turn(game_ply, t0 + movetime * 0.6)
    best = s.choose(state, p, 40)
    score, depth = s.best_score, s.depth_reached
    scored = [(score, best)]
    if abs(score) < module.WIN_BOUND:
        s.deadline = t0 + movetime
        try:
            d = max(1, depth - 1)
            for _, m in [x for x in s.ranked(state, p, 2) if x[1] != best][:top - 1]:
                s.path.clear()
                s.ext_limit = 2 * d
                child = board.play(state, p, m)
                scored.append((-s.search(child, 1 - p, d, -module.INFINITY, module.INFINITY, 1), m))
        except module.OutOfTime:
            pass
    return best, score, depth, [scored[0]] + sorted(scored[1:], key=lambda x: -x[0])


def _deep(task):
    path, cell, removed, line, movetime, top = task
    agent = new_agent(path, movetime)
    _, _, state = replay(agent, cell, removed, line)
    p = len(line) % 2
    key, t = canon(agent, state, p)
    best, score, depth, scored = multipv(agent, state, p, len(line), movetime, top)
    return dict(key=keystr(key), ply=len(line), cell=cell, removed=removed, line=line,
                move=to_canon(agent, t, best), score=score, depth=depth,
                top=[(sc, to_canon(agent, t, m)) for sc, m in scored])


def deep(args):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.abspath(args.agent)
    out = os.path.join(OUT, "deep.json")
    book = json.load(open(out)) if os.path.exists(out) else {}
    agent = new_agent(path, 1.0)
    starts = [(cell, removed) for cell in CLASSES for removed in range(NUM_SIZES)]
    # frontier: (cell, removed, line, seat we play) of positions with us to move
    frontier = [(c, r, [], 0) for c, r in starts]
    if args.second >= 1:                                       # we are player 2: any first move
        for c, r in starts:
            _, _, state = replay(agent, c, r, [])
            frontier += [(c, r, [game_move(m)], 1) for m in agent.board.moves(state, 0, agent.board.view(state))]
    for ply in range(max(args.first, args.second) + 1):
        layer = [f for f in frontier if len(f[2]) == ply]
        tasks, keys = [], set()
        for c, r, line, seat in layer:
            _, _, state = replay(agent, c, r, line)
            k = keystr(canon(agent, state, ply % 2)[0])
            if k not in keys:
                keys.add(k)
                if k not in book:
                    tasks.append((path, c, r, line, args.movetime, args.top))
        print(f"ply {ply}: {len(keys)} positions, {len(tasks)} to search", flush=True)
        t0 = time.time()
        with mp.get_context("fork").Pool(args.workers) as pool:
            for n, res in enumerate(pool.imap_unordered(_deep, tasks), 1):
                book[res["key"]] = res
                if n % 200 == 0:
                    print(f"  {n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
                    json.dump(book, open(out, "w"))
        json.dump(book, open(out, "w"))
        # expand: our book move, then every opponent reply, while within the seat's limit
        for c, r, line, seat in layer:
            limit = args.first if seat == 0 else args.second
            if ply + 2 > limit:
                continue
            board, reserves, state = replay(agent, c, r, line)
            key, t = canon(agent, state, ply % 2)
            entry = book[keystr(key)]
            mine = from_canon(agent, t, tuple(entry["move"]))
            after = agent.board.play(state, ply % 2, mine)
            line2 = line + [game_move(mine)]
            _, _, check = replay(agent, c, r, line2)
            assert check == after, "book move replay mismatch"
            view = agent.board.view(after)
            if agent.board.threats(after, ply % 2, view):
                continue                                       # we threaten to win: no book needed
            for m in agent.board.moves(after, 1 - ply % 2, view):
                frontier.append((c, r, line2 + [game_move(m)], seat))
    print(f"{len(book)} entries in {out}")


# ------------------------------------------------------------------------------- trials

def parse_line(line):
    """Return a line read back from JSON as game-format tuples."""
    return [(tuple(src) if src else None, tuple(dest), size) for src, dest, size in line]


def run_trial(job):
    path, cell, removed, line, cand, opp, movetime, t, seed = job
    module = mod(path)
    book = module.get_book()
    mapm = lambda m: (book.map(t, m[0]) if m[0] else 0, book.map(t, m[1]), m[2])
    bit = lambda rc: 1 << (rc[0] * 4 + rc[1])
    # map the line and the candidate move into frame t
    tline = []
    for src, dest, size in line + [game_move(cand)]:
        s2, d2, _ = mapm((bit(src) if src else 0, bit(dest), size))
        tline.append(game_move((s2, d2, size)))
    tcell = cell_of(book.map(t, bit(cell)))
    me = gg.Engine(path, movetime=movetime, style=STYLE)
    other = gg.Engine(os.path.join(gg.ROOT, "agents", opp + ".py"), movetime=movetime)
    seat = 1 + len(line) % 2
    first, second = (me, other) if seat == 1 else (other, me)
    g = gg.play_game(first, second, tcell, removed, tline, random.Random(seed))
    return dict(winner=g["winner"], seat=seat, plies=g["plies"], reason=g["reason"])


def _trial_job(job):
    key, cand, opp, t, rest = job[0], job[1], job[2], job[3], job[4:]
    res = run_trial(rest[0])
    res.update(key=key, cand=list(cand), opp=opp, t=t)
    return res


def _first_move(task):
    """Return the key of the position after opponent `opp` plays its first move from this start."""
    path, opp, cell, removed, movetime = task
    agent = new_agent(path, 1.0)
    other = gg.Engine(os.path.join(gg.ROOT, "agents", opp + ".py"), movetime=movetime).new_agent()
    board, reserves = gg.make_start(cell, removed)
    move = other.step(*helpers.copy_state(board, reserves), 1, 2)
    helpers.execute_move(board, reserves, 1, move)
    state = agent.board.load(board, reserves)
    return keystr(canon(agent, state, 1)[0])


def reached(path, opponents, movetime, workers):
    """Return the keys of the ply-1 positions the opponents (and our own agent) actually reach as
    player 1, from every obstacle cell and removed size."""
    names = list(opponents) + ["student_agent"]
    tasks = [(path, o, (r, c), removed, movetime) for o in names for r in range(4) for c in range(4)
             for removed in range(NUM_SIZES)]
    with mp.get_context("fork").Pool(workers) as pool:
        return set(pool.map(_first_move, tasks))


def trial(args):
    path = os.path.abspath(args.agent)
    book = json.load(open(os.path.join(OUT, "deep.json")))
    agent = new_agent(path, 1.0)
    jobs = []
    rng = random.Random(args.seed)
    keys = reached(path, args.opponents, args.movetime, args.workers) if 1 in args.plies else set()
    print(f"{len(keys)} ply-1 positions reached by the pool", flush=True)
    for key, e in book.items():
        if e["ply"] not in args.plies or abs(e["score"]) > 9e5:
            continue
        if e["ply"] == 1 and key not in keys:
            continue
        cands = [tuple(m) for sc, m in e["top"] if sc >= e["score"] - args.margin][:args.candidates]
        if len(cands) < 2:
            continue
        c, r, line = tuple(e["cell"]), e["removed"], parse_line(e["line"])
        _, _, state = replay(agent, c, r, line)
        _, t0 = canon(agent, state, len(line) % 2)
        for cand in cands:
            # every symmetry that keeps the start's obstacle class; 8 frames x pool
            for t in range(args.syms):
                for opp in args.opponents:
                    jobs.append((key, cand, opp, t, (path, c, r, line, from_canon(agent, t0, cand), opp, args.movetime, t,
                                                     rng.randrange(1 << 30))))
    rng.shuffle(jobs)
    out = os.path.join(OUT, "trial.jsonl")
    print(f"{len(jobs)} trial games -> {out}", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, open(out, "a") as f:
        for n, res in enumerate(pool.imap_unordered(_trial_job, jobs), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------- write

def write(args):
    path = os.path.abspath(args.agent)
    module = mod(path)
    book = json.load(open(os.path.join(OUT, "deep.json")))
    trials = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))       # key -> cand -> [W, D, L]
    tpath = os.path.join(OUT, "trial.jsonl")
    if os.path.exists(tpath):
        for line in open(tpath):
            g = json.loads(line)
            res = 0 if g["winner"] == g["seat"] else 1 if g["winner"] == 0 else 2
            trials[g["key"]][tuple(g["cand"])][res] += 1
    entries, changed = [], 0
    for key, e in book.items():
        move = tuple(e["move"])
        if key in trials:
            stats = trials[key]
            pts = lambda w: (w[0] + 0.5 * w[1]) / max(1, sum(w))
            base = stats.get(move, [0, 0, 0])
            best = max(stats, key=lambda m: (pts(stats[m]), -stats[m][2]))
            b = stats[best]
            n = sum(b)
            se = math.sqrt(max(pts(b) * (1 - pts(b)), 0.05) / max(n, 1))
            if best != move and sum(base) and pts(b) >= pts(base) + max(args.gain, 1.5 * se) and b[2] <= base[2]:
                print(f"  ply {e['ply']} {key}: {move} {base} -> {best} {b}")
                move, changed = best, changed + 1
        entries.append(module.Book.entry(tuple(int(x) for x in key.split(".")), move))
    out = os.path.join(OUT, "book.txt")
    open(out, "w").write(" ".join(entries))
    print(f"{len(entries)} entries ({changed} changed by trials) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["deep", "trial", "write"])
    ap.add_argument("--agent", default=os.path.join(gg.ROOT, "training", "versions", "draw-aware-book.py"))
    ap.add_argument("--first", type=int, default=2)
    ap.add_argument("--second", type=int, default=3)
    ap.add_argument("--movetime", type=float, default=4.0)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--plies", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--gain", type=float, default=0.08)
    ap.add_argument("--opponents", nargs="+", default=POOL)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--syms", type=int, default=4, help="symmetries (frames) per candidate and opponent")
    ap.add_argument("--style", default="{}", help="JSON style overrides for our agent")
    args = ap.parse_args()
    STYLE.update(json.loads(args.style))
    {"deep": deep, "trial": trial, "write": write}[args.cmd](args)
