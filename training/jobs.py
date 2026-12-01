"""The long-running jobs of the training ground. Each runs until it is stopped (Ctrl-C or SIGTERM;
the dashboard's Stop button), and picks up where it left off when started again.

  arena      plays game pairs between all current agents so every agent gets a rating; also
             replaces the oracle (the best agent with 5x the nodes) when a new agent leads
  spsa       tunes the 15 feature weights + contempt by SPSA (one set of weights that drifts)
  evolve     evolution: a population plays a round robin + the league; the best survive and
             have children (crossover + mutation)
  gradient   plays games, records every position, and fits the weights and a pattern table by
             gradient descent so that the evaluation predicts the result (Texel-style tuning)
  nn-spsa    a small neural network trained on top of the best SPSA agent: it plays, records
  nn-grad    raw positions and learns to correct that agent's evaluation (the same for the best
             gradient agent)
  realtime   the top agents, v1 and the oracle on the real clock: 2 s per move (oracle 10 s);
             checks move times and strikes
  test-fast  the testing arena (testing.py): a frozen roster, every pairing the same number of
  test-real  games, at the fast node budget or on the real clock

Run from the repository root, for example:
  env/bin/python training/jobs.py spsa --workers 7
  env/bin/python training/jobs.py evolve --workers 8 --pop 10 --keep 3 --games-per-pair 100
  env/bin/python training/jobs.py realtime --workers 4 --once
Usually training/pipeline.py starts them all (training/run_all.sh).
"""
import argparse
import math
import multiprocessing as mp
import os
import random
import signal
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import db
import gg
import league

CORE_PATH = os.path.join(gg.ROOT, league.CORE)
STOP = [False]
KEEP_CHECKPOINTS = 5          # older SPSA / gradient checkpoints are retired (kept in the database)


def _stop(signum, frame):
    STOP[0] = True


def _worker_init():
    """Workers must die on SIGTERM (pool.terminate sends it) and leave Ctrl-C to the job."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


# ------------------------------------------------------------------------------- worker side

_PROBE = []


def _record(board, reserves, p):
    """Return the features of the position for the player to move, or None if that player can
    win at once (such positions teach nothing)."""
    if not _PROBE:
        _PROBE.append(gg.agent_class(gg.load_version(CORE_PATH))())
    probe = _PROBE[0]
    state = probe.board.load(board, reserves)
    view = probe.board.view(state)
    if probe.board.threats(state, p - 1, view):
        return None
    return probe.evaluator.features(state, p - 1, view)


def _record_raw(board, reserves, p):
    """_record plus the network inputs of the position (the indices of the inputs that are on)."""
    found = _record(board, reserves, p)
    if found is None:
        return None
    probe = _PROBE[0]
    state = probe.board.load(board, reserves)
    return found + (gg.load_version(CORE_PATH).net_inputs(state, p - 1, probe.board),)


def play_task(task):
    """Play one game pair. Returns the score of A, the games as database rows and, if asked, the
    recorded positions with the result from the point of view of the player to move."""
    a, b = gg.Engine.from_spec(task["a"]), gg.Engine.from_spec(task["b"])
    record = {True: _record, "raw": _record_raw}.get(task.get("record"))
    score, games = gg.play_pair(a, b, task["cell"], task["removed"], task["opening"],
                                random.Random(task["seed"]), record)
    rows, samples = [], []
    for g in games:
        first, second = (task["a_id"], task["b_id"]) if g["a_seat"] == 1 else (task["b_id"], task["a_id"])
        rows.append(dict(p1=first, p2=second, winner=g["winner"], cell=task["cell"][0] * 4 + task["cell"][1],
                         removed=task["removed"], opening=len(task["opening"]), plies=g["plies"],
                         reason=g["reason"], strikes=g["strikes"], slowest=g["slowest"]))
        for p, sample, score in g["samples"]:                  # sample: (linear, patterns[, inputs])
            y = 1.0 if g["winner"] == p else 0.5 if g["winner"] == 0 else 0.0
            samples.append((*sample, y, score))
    return dict(score=score, games=rows, samples=samples, tag=task.get("tag"))


def spsa_task(task):
    """One SPSA step: '+' and '-' play each other, or each plays the same pair against the same
    opponent. Returns score(+) - score(-), between -1 and 1."""
    plus, minus = gg.Engine.from_spec(task["plus"]), gg.Engine.from_spec(task["minus"])
    args = (task["cell"], task["removed"], task["opening"])
    if task["opponent"] is None:
        score, _ = gg.play_pair(plus, minus, *args, random.Random(task["seed"]))
        return score - 1.0
    opponent = gg.Engine.from_spec(task["opponent"])
    score_plus, _ = gg.play_pair(plus, opponent, *args, random.Random(task["seed"]))
    score_minus, _ = gg.play_pair(minus, opponent, *args, random.Random(task["seed"]))
    return (score_plus - score_minus) / 2.0


# ------------------------------------------------------------------------------- the job frame

class Job:
    """What every job shares: the database, a pool of worker processes, logs and heartbeats."""

    def __init__(self, name, args):
        self.name, self.args = name, args
        self.con = db.connect()
        db.job_started(self.con, name, vars(args))
        league.register(self.con, args.nodes)
        self.rng = random.Random(args.seed if args.seed is not None else time.time_ns())
        self.core = gg.load_version(CORE_PATH)
        self.pool = mp.get_context("fork").Pool(args.workers, _worker_init, maxtasksperchild=400)
        self.lo, self.hi = (int(x) for x in args.opening.split("-"))

    def log(self, msg, level="info"):
        db.log(self.con, self.name, msg, level)

    def beat(self, info):
        db.job_heartbeat(self.con, self.name, info)

    def start(self):
        """Return (cell, removed, opening, seed): a random start and opening."""
        cell, removed = gg.SETUPS[self.rng.randrange(len(gg.SETUPS))]
        opening = gg.random_opening(cell, removed, self.rng.randint(self.lo, self.hi), self.rng)
        return cell, removed, opening, self.rng.randrange(1 << 30)

    def pair_task(self, a, b, record=False, tag=None):
        cell, removed, opening, seed = self.start()
        return dict(a=db.engine(a).spec(), b=db.engine(b).spec(), a_id=a["id"], b_id=b["id"], cell=cell,
                    removed=removed, opening=opening, seed=seed, record=record, tag=tag)

    def run(self, tasks, pool_name, every=None, label=""):
        """Play the pair tasks, store the games, and return the results (fewer if stopped)."""
        results, start, buffer = [], time.time(), []
        every = every or max(1, len(tasks) // 10)
        for result in self.pool.imap_unordered(play_task, tasks):
            results.append(result)
            buffer += [g for g in result["games"] if g["p1"] != g["p2"]]
            if len(buffer) >= 40 or len(results) == len(tasks):
                db.add_games(self.con, pool_name, self.name, buffer)
                buffer = []
            if len(results) % every == 0 and len(results) < len(tasks):
                done = len(results) / len(tasks)
                left = (time.time() - start) / done * (1 - done)
                self.beat(f"{label}{len(results)}/{len(tasks)} pairs, about {left / 60:.0f} min left")
            if STOP[0]:
                break
        if buffer:
            db.add_games(self.con, pool_name, self.name, buffer)
        return results

    def close(self, status="stopped"):
        self.pool.terminate()
        db.job_heartbeat(self.con, self.name, "", status)
        self.log(f"{self.name} {status}")


def theta_of(core, model=None):
    """Return the tuned numbers of a model as one flat dict: the 16 weights and contempt."""
    model = model or {}
    theta = {**core.WEIGHTS, **model.get("weights", {})}
    theta["contempt"] = model.get("style", {}).get("contempt", core.STYLE["contempt"])
    return {k: float(v) for k, v in theta.items()}


def model_of(theta):
    """Return the model for a flat dict made by theta_of."""
    return {"weights": {k: round(v, 4) for k, v in theta.items() if k != "contempt"},
            "style": {"contempt": round(theta["contempt"], 3)}}


def scale_of(name, value, fraction):
    """Return the size of a step for one number: a fraction of it, at least 0.5 (3 for contempt)."""
    return max(abs(value) * fraction, 3.0 if name == "contempt" else 0.5)


def short(theta, names=None):
    """Return the numbers as short text for the logs."""
    names = names or theta
    return ", ".join(f"{n} {theta[n]:.2f}" for n in names)


def retire_old(con, method, keep=KEEP_CHECKPOINTS):
    """Retire all but the newest `keep` active checkpoints of a method."""
    active = db.list_agents(con, "fast", ("active",), method)
    for agent in active[:-keep]:
        db.set_status(con, agent["id"], "retired")


# ------------------------------------------------------------------------------- arena

def arena(args):
    """Play pairs between the current agents for ever, so that every agent gets a rating."""
    job = Job("arena", args)
    con, rng = job.con, job.rng
    refreshed = snapshot = oracle_time = 0.0
    batches = 0
    while not STOP[0]:
        now = time.time()
        if now - refreshed > 300 or batches == 0:
            agents = db.list_agents(con, "fast", ("active", "kept", "anchor", "league", "oracle"))
            ratings = db.ratings(con, "fast")
            counts = {}
            for r in con.execute("SELECT p1, p2, COUNT(*) FROM games WHERE pool='fast' GROUP BY p1, p2"):
                key = tuple(sorted((r[0], r[1])))
                counts[key] = counts.get(key, 0) + r[2]
            refreshed = now
        if now - snapshot > 600:
            for pool in ("fast", "real"):
                current = db.ratings(con, pool)
                db.add_progress(con, f"ratings-{pool}", int(now),
                                {a: [round(r["elo"], 1), round(r["se"], 1), r["games"]] for a, r in current.items()})
            snapshot = now
        if league.oracle(con) is None or now - oracle_time > args.oracle_minutes * 60:
            refresh_oracle(job, ratings)
            oracle_time = now
            refreshed = 0.0
            continue
        if len(agents) < 2:
            time.sleep(10)
            continue
        tasks = [job.pair_task(*pick_pair(agents, ratings, counts, rng)) for _ in range(args.workers * 2)]
        results = job.run(tasks, "fast")
        batches += 1
        games = [g for r in results for g in r["games"]]
        draws = sum(g["winner"] == 0 for g in games)
        for r in results:
            for g in r["games"]:
                key = tuple(sorted((g["p1"], g["p2"])))
                counts[key] = counts.get(key, 0) + 1
        if batches % 5 == 1:
            job.log(f"batch {batches}: {len(games)} games, {draws / max(len(games), 1):.0%} draws, "
                    f"{len(agents)} agents in play")
        job.beat(f"{batches} batches, {sum(counts.values())} games in the fast pool")
    job.close()


def pick_pair(agents, ratings, counts, rng):
    """Pick who plays next: agents with few games first, against opponents of similar strength
    that they have not met often."""
    def games(a):
        return ratings.get(a["id"], {}).get("games", 0)

    def elo(a):
        return ratings.get(a["id"], {}).get("elo", 1000.0)

    first = league.sample([(a, 1.0 / math.sqrt(1 + games(a))) for a in agents], rng)
    options = []
    for b in agents:
        if b["id"] == first["id"]:
            continue
        met = counts.get(tuple(sorted((first["id"], b["id"]))), 0)
        options.append((b, math.exp(-abs(elo(first) - elo(b)) / 250.0) / (1 + met / 20.0)))
    return first, league.sample(options, rng)


def refresh_oracle(job, ratings):
    """Make the best agent the oracle (5x its nodes) if it is not the oracle already."""
    con = job.con
    best = league.leaders(con, 1, min_games=150, ratings=ratings)
    best = best[0] if best else db.get_agent(con, "v1")
    current = league.oracle(con)
    if current is not None and current["parent"] == best["id"]:
        return
    number = db.next_number(con, "oracle-")
    id = f"oracle-{number:02d}"
    db.add_agent(con, id, "oracle", best["path"], best["model"], (best["nodes"] or job.args.nodes) * job.args.oracle_factor,
                 None, "fast", parent=best["id"], status="oracle",
                 note=f"{best['id']} with {job.args.oracle_factor}x the nodes")
    if current is not None:
        db.set_status(con, current["id"], "retired")
    job.log(f"new oracle {id}: {best['id']} with {job.args.oracle_factor}x the nodes"
            + (f" (replaces {current['id']})" if current else ""))


# ------------------------------------------------------------------------------- SPSA

def spsa(args):
    """SPSA on the 15 weights (line_2 fixed as the unit) and contempt. See training/README.md."""
    job = Job("spsa", args)
    con, rng, core = job.con, job.rng, job.core
    step, saved = db.last_progress(con, "spsa")
    if saved:
        k, theta = saved["k"], saved["theta"]
        job.log(f"resuming at pair {k}")
    else:
        k, theta = 0, theta_of(core)
        job.log(f"starting from v1's weights; {args.horizon} pairs to reach the final step size")
    names = [n for n in theta if n != args.fixed]
    start_theta = theta_of(core)
    c_end = {n: scale_of(n, start_theta[n], args.c) for n in names}
    a_end = {n: args.r * c_end[n] ** 2 for n in names}
    A, N = args.horizon / 10, args.horizon
    opponents, refreshed = [], 0.0
    last_checkpoint = k // args.checkpoint_every
    spec = lambda t: db.engine(dict(id="spsa", path=league.CORE, model=model_of(t), nodes=args.nodes,
                                    movetime=None)).spec()

    def submit(kj):
        """Send one step to a worker, made from the current weights."""
        kj = min(kj, N)
        ck = {n: c_end[n] * ((N + 1) / (kj + 1)) ** 0.101 for n in names}
        sign = {n: rng.choice((-1, 1)) for n in names}
        plus = {**theta, **{n: theta[n] + ck[n] * sign[n] for n in names}}
        minus = {**theta, **{n: theta[n] - ck[n] * sign[n] for n in names}}
        opponent = None if rng.random() < args.self_ratio else league.sample(opponents, rng)
        cell, removed, opening, seed = job.start()
        task = dict(plus=spec(plus), minus=spec(minus), cell=cell, removed=removed, opening=opening,
                    seed=seed, opponent=db.engine(opponent).spec() if opponent else None)
        return (job.pool.apply_async(spsa_task, (task,)), kj, ck, sign, opponent["id"] if opponent else "self")

    # Steps run continuously: as soon as a worker finishes, the weights move and a new step starts
    # from them. (Waiting for a whole batch left most workers idle behind the slowest game.)
    pending, submitted, finished = [], k, []
    while not STOP[0]:
        if time.time() - refreshed > 600:
            # The slow opponents (the oracle, deep: 4-5x the nodes) would hold up the steps; the
            # arena and the evolution still play them.
            opponents = [(a, w) for a, w in league.opponents(con)
                         if (a["nodes"] or args.nodes) <= args.nodes * 1.5]
            refreshed = time.time()
        while len(pending) < args.workers + 2:
            pending.append(submit(submitted))
            submitted += 1
        ready = [item for item in pending if item[0].ready()]
        if not ready:
            time.sleep(0.2)
            continue
        for item in ready:
            pending.remove(item)
            result = item[0].get()
            _, kj, ck, sign, who = item
            for n in names:
                ak = a_end[n] * ((A + N) / (A + kj + 1)) ** 0.602
                theta[n] += ak * result / (ck[n] * sign[n])
            k += 1
            finished.append((result, who))
        if len(finished) >= args.workers:
            decisive = sum(r != 0 for r, _ in finished)
            db.add_progress(con, "spsa", k, dict(k=k, theta=theta, decisive=decisive, batch=len(finished),
                                                 opponents=[w for _, w in finished]))
            moved = sorted(names, key=lambda n: -abs(theta[n] - start_theta[n]) / c_end[n])[:4]
            job.log(f"pairs {k}: {decisive}/{len(finished)} decisive | most moved: {short(theta, moved)}")
            job.beat(f"{k} pairs")
            finished = []
        if k // args.checkpoint_every > last_checkpoint:
            last_checkpoint = k // args.checkpoint_every
            previous = db.list_agents(con, "fast", None, "spsa")
            id = f"spsa-{k:06d}"
            db.add_agent(con, id, "spsa", league.CORE, model_of(theta), args.nodes, None, "fast",
                         parent=previous[-1]["id"] if previous else "v1", generation=k,
                         note=f"SPSA after {k} pairs")
            retire_old(con, "spsa")
            job.log(f"checkpoint {id} added to the arena")
    job.close()


# ------------------------------------------------------------------------------- evolution

def evolve(args):
    """Evolution: round robin + league games, keep the best, breed the next generation."""
    job = Job("evolve", args)
    con, rng, core = job.con, job.rng, job.core
    step, saved = db.last_progress(con, "evolve")
    for stale in db.list_agents(con, "fast", ("active",), "evolution"):
        db.set_status(con, stale["id"], "retired")             # from a generation that was stopped
    if saved:
        generation = saved["generation"] + 1
        parents = [db.get_agent(con, id) for id in saved["survivors"]]
        population = [(p["id"], theta_of(core, p["model"]), p["parent"]) for p in parents]
        for p in parents:
            db.set_status(con, p["id"], "kept")
        job.log(f"resuming at generation {generation} from {', '.join(saved['survivors'])}")
    else:
        generation, population = 0, [(None, theta_of(core), "v1")]
        job.log(f"generation 0 starts from v1's weights and {args.pop - 1} mutations of them")
    names = [n for n in theta_of(core) if n != args.fixed]
    while not STOP[0] and (not args.generations or generation < args.generations):
        started = time.time()
        population = population + [breed(population, names, rng, args.sigma, generation)
                                   for _ in range(args.pop - len(population))]
        members = []
        for i, (id, theta, parent) in enumerate(population):
            if id is None:
                id = f"evo-g{generation:03d}-{i:02d}"
                db.add_agent(con, id, "evolution", league.CORE, model_of(theta), args.nodes, None, "fast",
                             parent=parent, generation=generation, note=f"generation {generation}")
            members.append(db.get_agent(con, id))
        ids = {m["id"] for m in members}
        rivals = [a for a, _ in league.opponents(con, exclude=ids)]
        tasks = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                tasks += [job.pair_task(members[i], members[j]) for _ in range(args.games_per_pair // 2)]
            tasks += [job.pair_task(members[i], rival) for rival in rivals for _ in range(args.league_pairs)]
        rng.shuffle(tasks)
        job.log(f"generation {generation}: {len(members)} agents, {len(tasks) * 2} games "
                f"({args.games_per_pair} per pairing + {args.league_pairs * 2} against each of {len(rivals)} league opponents)")
        results = job.run(tasks, "fast", label=f"generation {generation}: ")
        if STOP[0]:
            break
        fitted = db.fit_ratings([(g["p1"], g["p2"], 1.0 if g["winner"] == 1 else 0.5 if g["winner"] == 0 else 0.0)
                                 for r in results for g in r["games"]], "v1")
        ranked = sorted(members, key=lambda m: -fitted.get(m["id"], (0,))[0])
        survivors = ranked[:args.keep]
        for m in members:
            db.set_status(con, m["id"], "kept" if m in survivors else "retired")
        table = [dict(id=m["id"], elo=round(fitted[m["id"]][0], 1), se=round(fitted[m["id"]][1], 1),
                      score=round(fitted[m["id"]][3], 3), parent=m["parent"], theta=theta_of(core, m["model"]))
                 for m in ranked if m["id"] in fitted]
        minutes = (time.time() - started) / 60
        db.add_progress(con, "evolve", generation, dict(generation=generation, survivors=[m["id"] for m in survivors],
                                                        members=table, minutes=minutes,
                                                        league={r["id"]: round(fitted[r["id"]][0], 1)
                                                                for r in rivals if r["id"] in fitted}))
        job.log(f"generation {generation} done in {minutes:.0f} min. Kept: "
                + ", ".join(f"{t['id']} ({t['elo']:.0f} ±{t['se']:.0f})" for t in table[:args.keep])
                + f". Worst: {table[-1]['id']} ({table[-1]['elo']:.0f})")
        population = [(m["id"], theta_of(core, m["model"]), m["parent"]) for m in survivors]
        generation += 1
    job.close()


def breed(population, names, rng, sigma, generation):
    """Return a child: each number from one of two random parents, plus a little noise."""
    mother = rng.choice(population)
    father = rng.choice([p for p in population if p is not mother] or population)
    child = dict(mother[1])
    for n in names:
        if rng.random() < 0.5:
            child[n] = father[1][n]
        child[n] += rng.gauss(0.0, sigma * scale_of(n, child[n], 1.0))
    parent = (mother[0] or "v1") if mother is father else f"{mother[0] or 'v1'} x {father[0] or 'v1'}"
    return (None, child, parent)


# ------------------------------------------------------------------------------- gradient descent

PATTERN_SLOTS = 3 * 4096
DUMMY = PATTERN_SLOTS             # index of a value fixed at 0, for lines that are missing


def pattern_maps():
    """Return (canon, swapped): for every pattern index kind * 4096 + p, the index of its shared
    value, and the index of the value of the same line with the colours swapped.

    A line read backwards is the same line, so p and its reverse share one value. The value of a
    pattern is u[canon] - u[swapped], so swapping the colours flips the sign: the evaluation of a
    position for one player is minus its evaluation for the other, as negamax needs."""
    p = np.arange(4096)
    fields = [(p >> (3 * i)) & 7 for i in range(4)]

    def pack(f):
        return f[0] | (f[1] << 3) | (f[2] << 6) | (f[3] << 9)

    reverse = pack(fields[::-1])
    swap = pack([np.where(f != 0, f ^ 4, 0) for f in fields])
    reverse_of_swap = reverse[swap]
    canon, swapped = np.zeros(PATTERN_SLOTS, dtype=np.int64), np.zeros(PATTERN_SLOTS, dtype=np.int64)
    for kind in range(3):
        canon[kind * 4096:(kind + 1) * 4096] = kind * 4096 + np.minimum(p, reverse)
        swapped[kind * 4096:(kind + 1) * 4096] = kind * 4096 + np.minimum(swap, reverse_of_swap)
    return canon, swapped


class Texel:
    """Logistic regression from positions to results: P(win) = sigmoid(evaluation / K), where the
    evaluation is w . features + the pattern values of the open lines. Fitted with Adam."""

    def __init__(self, w, u, scale):
        self.w, self.u, self.K = w.astype(np.float64), u.astype(np.float64), scale
        self.canon, self.swapped = pattern_maps()

    def prepare(self, P):
        valid = P >= 0
        safe = np.where(valid, P, 0)
        return np.where(valid, self.canon[safe], DUMMY), np.where(valid, self.swapped[safe], DUMMY)

    def evaluate(self, X, pos, neg, w=None, u=None):
        w = self.w if w is None else w
        u = self.u if u is None else u
        return X @ w + u[pos].sum(1) - u[neg].sum(1)

    def loss(self, X, pos, neg, y):
        p = 1 / (1 + np.exp(-np.clip(self.evaluate(X, pos, neg) / self.K, -30, 30)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    def fit(self, X, pos, neg, y, epochs, lr, l2_w, l2_u, batch=4096, rng=None):
        rng = rng or np.random.default_rng(0)
        params = [self.w, self.u]
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        t = 0
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                idx = order[start:start + batch]
                Xb, pb, nb, yb = X[idx], pos[idx], neg[idx], y[idx]
                p = 1 / (1 + np.exp(-np.clip(self.evaluate(Xb, pb, nb) / self.K, -30, 30)))
                g = (p - yb) / (self.K * len(idx))
                grad_w = Xb.T @ g + l2_w * self.w
                grad_u = np.zeros_like(self.u)
                np.add.at(grad_u, pb, g[:, None])
                np.add.at(grad_u, nb, -g[:, None])
                grad_u += l2_u * self.u
                grad_u[DUMMY] = 0.0
                t += 1
                for q, grad, mq, vq in zip(params, (grad_w, grad_u), m, v):
                    mq *= 0.9
                    mq += 0.1 * grad
                    vq *= 0.999
                    vq += 0.001 * grad * grad
                    q -= lr * (mq / (1 - 0.9 ** t)) / (np.sqrt(vq / (1 - 0.999 ** t)) + 1e-8)
                self.u[DUMMY] = 0.0

    def table(self):
        """Return the pattern table the agent reads: 3 x 4096 values."""
        return (self.u[self.canon] - self.u[self.swapped]).reshape(3, 4096)


def gradient(args):
    """Play, record, fit, publish a new checkpoint; repeat."""
    job = Job("gradient", args)
    con, rng, core = job.con, job.rng, job.core
    folder = os.path.join(db.RESULTS, "gradient")
    os.makedirs(folder, exist_ok=True)
    state_path = os.path.join(folder, "state.npz")
    names = list(core.FEATURES)
    if os.path.exists(state_path):
        state = np.load(state_path)
        w, u, iteration = state["w"], state["u"], int(state["iteration"])
        job.log(f"resuming after iteration {iteration}")
    else:
        w = np.array([core.WEIGHTS[n] for n in names], dtype=np.float64)
        u = np.zeros(PATTERN_SLOTS + 1)
        iteration = 0
        db.add_agent(con, "grad-0000", "gradient", league.CORE, {}, args.nodes, None, "fast", parent="v1",
                     generation=0, note="the starting point: v1's weights, no pattern table")
        job.log("iteration 0 plays with v1's weights and no pattern table")
    texel = Texel(w, u, args.scale)
    while not STOP[0]:
        started = time.time()
        current = db.list_agents(con, "fast", None, "gradient")[-1]
        opponents = league.opponents(con, exclude=(current["id"],))
        tasks = []
        for _ in range(args.games_per_iter // 2):
            rival = current if rng.random() < args.self_ratio else league.sample(opponents, rng)
            tasks.append(job.pair_task(current, rival, record=True))
        results = job.run(tasks, "fast", label=f"iteration {iteration + 1} games: ")
        if STOP[0]:
            break
        samples = [s for r in results for s in r["samples"]]
        X = np.array([s[0] for s in samples], dtype=np.float32)
        P = np.full((len(samples), 10), -1, dtype=np.int16)
        for i, s in enumerate(samples):
            P[i, :len(s[1])] = s[1]
        y = np.array([s[2] for s in samples], dtype=np.float32)
        S = np.array([np.nan if s[3] is None else s[3] for s in samples], dtype=np.float64)
        iteration += 1
        np.savez_compressed(os.path.join(folder, f"data-{iteration:04d}.npz"), X=X, P=P, y=y, S=S)
        files = sorted(f for f in os.listdir(folder) if f.startswith("data-"))[-args.buffer_iters:]
        data = [np.load(os.path.join(folder, f)) for f in files]
        X = np.concatenate([d["X"] for d in data]).astype(np.float64)
        P = np.concatenate([d["P"] for d in data]).astype(np.int64)
        y = np.concatenate([d["y"] for d in data]).astype(np.float64)
        S = np.concatenate([d["S"] if "S" in d else np.full(len(d["y"]), np.nan) for d in data])
        # The target mixes two labels, as Stockfish's network training does: what the search said
        # about the position (precise but limited by its depth) and how the game ended (true but
        # noisy: most games are draws and one late move decides the rest).
        searched = np.isfinite(S)
        from_search = 1 / (1 + np.exp(-np.clip(np.where(searched, S, 0.0) / args.scale, -30, 30)))
        target = np.where(searched, args.lam * from_search + (1 - args.lam) * y, y)
        pos, neg = texel.prepare(P)
        order = np.random.default_rng(iteration).permutation(len(y))
        cut = max(1, len(y) // 10)
        val, train = order[:cut], order[cut:]
        before = texel.loss(X[val], pos[val], neg[val], target[val])
        texel.fit(X[train], pos[train], neg[train], target[train], args.epochs, args.lr, args.l2_w, args.l2_u,
                  rng=np.random.default_rng(iteration))
        train_loss = texel.loss(X[train], pos[train], neg[train], target[train])
        val_loss = texel.loss(X[val], pos[val], neg[val], target[val])
        result_loss = texel.loss(X[val], pos[val], neg[val], y[val])
        prior = float(np.clip(target[train].mean(), 1e-6, 1 - 1e-6))
        constant = float(-(target[val] * np.log(prior) + (1 - target[val]) * np.log(1 - prior)).mean())
        # With soft targets even a perfect model has a loss > 0 (the entropy of the targets), so
        # "explained" says how much of the gap between a constant guess and that floor is closed.
        t = np.clip(target[val], 1e-6, 1 - 1e-6)
        floor = float(-(t * np.log(t) + (1 - t) * np.log(1 - t)).mean())
        explained = (constant - val_loss) / (constant - floor) if constant - floor > 1e-9 else 0.0
        decisive = y[val] != 0.5
        guess = texel.evaluate(X[val][decisive], pos[val][decisive], neg[val][decisive]) > 0
        accuracy = float((guess == (y[val][decisive] == 1)).mean()) if decisive.any() else 0.0
        np.savez(state_path, w=texel.w, u=texel.u, iteration=iteration)
        id = f"grad-{iteration:04d}"
        table_path = os.path.join("models", f"{id}.npy")
        table = texel.table()
        np.save(os.path.join(db.RESULTS, table_path), table.astype(np.float32))
        weights = {n: round(float(v), 4) for n, v in zip(names, texel.w)}
        db.add_agent(con, id, "gradient", league.CORE, {"weights": weights, "patterns": table_path}, args.nodes,
                     None, "fast", parent=current["id"], generation=iteration,
                     note=f"fitted on {len(y)} positions from {len(files)} iterations")
        retire_old(con, "gradient")
        minutes = (time.time() - started) / 60
        db.add_progress(con, "gradient", iteration, dict(
            iteration=iteration, positions=int(len(y)), new_positions=len(samples), loss_before=before,
            train_loss=train_loss, val_loss=val_loss, constant_loss=constant, accuracy=accuracy,
            result_loss=result_loss, searched=float(searched.mean()), lam=args.lam, floor=floor,
            explained=explained,
            weights=weights, table_max=float(np.abs(table).max()), table_used=int((np.abs(table) > 1e-3).sum()),
            minutes=minutes))
        job.log(f"iteration {iteration}: {len(samples)} new positions ({len(y)} in the buffer, "
                f"{searched.mean():.0%} with a search score), validation loss "
                f"{before:.4f} -> {val_loss:.4f} (a constant guess: {constant:.4f}, perfect: {floor:.4f}; "
                f"{explained:.0%} of the gap closed), right on {accuracy:.0%} of "
                f"decisive positions; {id} added to the arena ({minutes:.0f} min)")
        job.beat(f"iteration {iteration}")
    job.close()


# ------------------------------------------------------------------------------- neural network

NET_INPUTS = 136
NET_SLOTS = 32                    # inputs that can be on at once: 16 pieces + 6 hands + 1 obstacle, padded


class NetFit:
    """The correction network: P(win) = sigmoid((base + net(inputs)) / K), where `base` is the base
    agent's evaluation (kept fixed) and net is 136 inputs -> H hidden (ReLU) -> 1. Fitted with Adam.
    w2 starts at 0, so a new network changes nothing until it has learned something."""

    def __init__(self, params, hidden, rng):
        if params is None:
            params = (rng.normal(0, 0.1, (NET_INPUTS, hidden)), np.full(hidden, 0.05), np.zeros(hidden), 0.0)
        self.W1, self.b1, self.w2 = (np.array(q, dtype=np.float64) for q in params[:3])
        self.b2 = np.array([float(params[3])])

    def params(self):
        return self.W1, self.b1, self.w2, float(self.b2[0])

    def forward(self, X):
        A = X @ self.W1 + self.b1
        Hd = np.maximum(A, 0.0)
        return A, Hd, Hd @ self.w2 + self.b2[0]

    def loss(self, X, base, t, K, with_net=True):
        out = self.forward(X)[2] if with_net else 0.0
        p = np.clip(1 / (1 + np.exp(-np.clip((base + out) / K, -30, 30))), 1e-6, 1 - 1e-6)
        return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).mean())

    def fit(self, X, base, t, K, epochs, lr, l2, rng, batch=2048):
        params = [self.W1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(q) for q in params]
        v = [np.zeros_like(q) for q in params]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(t))
            for start in range(0, len(t), batch):
                idx = order[start:start + batch]
                Xb = X[idx]
                A, Hd, out = self.forward(Xb)
                p = 1 / (1 + np.exp(-np.clip((base[idx] + out) / K, -30, 30)))
                g = (p - t[idx]) / (K * len(idx))                  # d loss / d out
                dH = np.outer(g, self.w2) * (A > 0)
                grads = [Xb.T @ dH + l2 * self.W1, dH.sum(0), Hd.T @ g + l2 * self.w2, np.array([g.sum()])]
                step += 1
                for q, grad, mq, vq in zip(params, grads, m, v):
                    mq *= 0.9
                    mq += 0.1 * grad
                    vq *= 0.999
                    vq += 0.001 * grad * grad
                    q -= lr * (mq / (1 - 0.9 ** step)) / (np.sqrt(vq / (1 - 0.999 ** step)) + 1e-8)


def dense_inputs(I):
    """Return the 0/1 input matrix (positions x 136) for the padded index rows I (-1 = none)."""
    X = np.zeros((len(I), NET_INPUTS + 1), dtype=np.float32)
    rows = np.repeat(np.arange(len(I)), I.shape[1])
    X[rows, np.where(I >= 0, I, NET_INPUTS).ravel()] = 1.0
    return X[:, :NET_INPUTS]


def base_scores(core, model, X, P):
    """Return the base agent's evaluation of the recorded positions: weights . features + its
    pattern table (the same sum the agent computes)."""
    weights = {**core.WEIGHTS, **model.get("weights", {})}
    w = np.array([weights[n] for n in core.FEATURES], dtype=np.float64)
    score = X @ w
    if model.get("patterns"):
        table = np.load(os.path.join(db.RESULTS, model["patterns"])).astype(np.float64).ravel()
        score += np.where(P >= 0, table[np.where(P >= 0, P, 0)], 0.0).sum(1)
    return score


def pick_base(con, method, min_games):
    """Return the best agent of a method (by Elo, with enough games), else its newest one."""
    ranked = [a for a in league.leaders(con, 10**6, min_games=min_games) if a["method"] == method]
    if ranked:
        return ranked[0]
    found = db.list_agents(con, "fast", ("active", "kept"), method)
    return found[-1] if found else db.get_agent(con, "v1")


def speed_ratio(job, model, net_path, count=24, nodes=8000):
    """Return (nodes per CPU second with the network) / (without it), measured on the same
    positions. The fast pool gives every agent the same nodes, so a slower agent would search as
    deep as the others there but not on the real clock; its node budget is cut by this ratio."""
    rng = random.Random(7)
    positions = []
    for _ in range(count):
        cell, removed = gg.SETUPS[rng.randrange(len(gg.SETUPS))]
        board, reserves = gg.make_start(cell, removed)
        opening = gg.random_opening(cell, removed, rng.randint(4, 12), rng)
        for i, (src, dest, size) in enumerate(opening):
            gg.helpers.execute_move(board, reserves, 1 + i % 2, gg.helpers.Move(src, dest, size))
        positions.append((board, reserves, 1 + len(opening) % 2))
    with_net = db.engine(dict(id="probe", path=league.CORE, model={**model, "net": net_path}, nodes=nodes,
                              movetime=None))
    without = db.engine(dict(id="probe", path=league.CORE, model={k: v for k, v in model.items() if k != "net"},
                             nodes=nodes, movetime=None))
    rate = {}
    for round_ in range(4):                                # alternated, against drifts in machine load
        for name, engine in (("net", with_net), ("base", without)):
            spent = searched = 0
            for board, reserves, p in (positions[:4] if round_ == 0 else positions):
                agent = engine.new_agent()
                start = time.process_time()
                agent.step(*gg.helpers.copy_state(board, reserves), p, 3 - p)
                spent += time.process_time() - start
                searched += agent.searcher.nodes
            if round_:                                     # round 0 only warms up the caches
                rate[name] = rate.get(name, 0) + searched / max(spent, 1e-9)
    return min(1.0, max(0.2, rate["net"] / rate["base"]))


def network(args):
    """Train a correction network on top of the best agent of a method; repeat. See NetFit."""
    job = Job(args.job, args)
    con, rng, core = job.con, job.rng, job.core
    method, base_method = args.job, {"nn-spsa": "spsa", "nn-grad": "gradient"}[args.job]
    folder = os.path.join(db.RESULTS, args.job)
    os.makedirs(folder, exist_ok=True)
    state_path = os.path.join(folder, "state.npz")
    nrng = np.random.default_rng(args.seed)
    if os.path.exists(state_path):
        saved = np.load(state_path)
        net = NetFit((saved["W1"], saved["b1"], saved["w2"], float(saved["b2"])), args.hidden, nrng)
        iteration = int(saved["iteration"])
        job.log(f"resuming after iteration {iteration}")
    else:
        net, iteration = NetFit(None, args.hidden, nrng), 0
    while not STOP[0]:
        started = time.time()
        players = db.list_agents(con, "fast", None, method)
        if not players:                                    # iteration 0: the base agent, no network yet
            base = pick_base(con, base_method, args.min_games)
            db.add_agent(con, f"{method}-0000", method, league.CORE, dict(base["model"]), base["nodes"], None, "fast",
                         parent=base["id"], generation=0, note=f"the starting point: {base['id']} without a network")
            job.log(f"iteration 0 plays as {base['id']} without a network")
            players = db.list_agents(con, "fast", None, method)
        current = players[-1]
        opponents = league.opponents(con, exclude=(current["id"],))
        tasks = []
        for _ in range(args.games_per_iter // 2):
            rival = current if rng.random() < args.self_ratio else league.sample(opponents, rng)
            tasks.append(job.pair_task(current, rival, record="raw"))
        results = job.run(tasks, "fast", label=f"iteration {iteration + 1} games: ")
        if STOP[0]:
            break
        samples = [s for r in results for s in r["samples"]]
        X = np.array([s[0] for s in samples], dtype=np.float32)
        P = np.full((len(samples), 10), -1, dtype=np.int16)
        I = np.full((len(samples), NET_SLOTS), -1, dtype=np.int16)
        for i, s in enumerate(samples):
            P[i, :len(s[1])] = s[1]
            I[i, :len(s[2])] = s[2]
        y = np.array([s[3] for s in samples], dtype=np.float32)
        S = np.array([np.nan if s[4] is None else s[4] for s in samples], dtype=np.float64)
        iteration += 1
        np.savez_compressed(os.path.join(folder, f"data-{iteration:04d}.npz"), X=X, P=P, I=I, y=y, S=S)
        # Both network jobs record the same kind of positions: each learns from the other's too.
        files = []
        for name in ("nn-spsa", "nn-grad"):
            other = os.path.join(db.RESULTS, name)
            if os.path.isdir(other):
                files += [os.path.join(other, f) for f in
                          sorted(f for f in os.listdir(other) if f.startswith("data-"))[-args.buffer_iters:]]
        data = [np.load(f) for f in files]
        X = np.concatenate([d["X"] for d in data]).astype(np.float64)
        P = np.concatenate([d["P"] for d in data]).astype(np.int64)
        I = np.concatenate([d["I"] for d in data]).astype(np.int64)
        y = np.concatenate([d["y"] for d in data]).astype(np.float64)
        S = np.concatenate([d["S"] for d in data])
        base = pick_base(con, base_method, args.min_games)   # re-picked every iteration (like the oracle)
        B = base_scores(core, base["model"], X, P)
        searched = np.isfinite(S)
        from_search = 1 / (1 + np.exp(-np.clip(np.where(searched, S, 0.0) / args.scale, -30, 30)))
        target = np.where(searched, args.lam * from_search + (1 - args.lam) * y, y)
        D = dense_inputs(I)
        order = np.random.default_rng(iteration).permutation(len(y))
        cut = max(1, len(y) // 10)
        val, train = order[:cut], order[cut:]
        base_loss = net.loss(D[val], B[val], target[val], args.scale, with_net=False)
        before = net.loss(D[val], B[val], target[val], args.scale)
        net.fit(D[train], B[train], target[train], args.scale, args.epochs, args.lr, args.l2,
                np.random.default_rng(iteration))
        val_loss = net.loss(D[val], B[val], target[val], args.scale)
        t = np.clip(target[val], 1e-6, 1 - 1e-6)
        floor = float(-(t * np.log(t) + (1 - t) * np.log(1 - t)).mean())
        closed = (base_loss - val_loss) / (base_loss - floor) if base_loss - floor > 1e-9 else 0.0
        correction = np.abs(net.forward(D[val])[2])
        W1, b1, w2, b2 = net.params()
        np.savez(state_path, W1=W1, b1=b1, w2=w2, b2=b2, iteration=iteration)
        id = f"{method}-{iteration:04d}"
        net_path = os.path.join("models", f"{id}.npz")
        np.savez(os.path.join(db.RESULTS, net_path), W1=W1, b1=b1, w2=w2, b2=b2)
        model = {**base["model"], "net": net_path}
        ratio = speed_ratio(job, model, os.path.join(db.RESULTS, net_path))
        nodes = int(round((base["nodes"] or args.nodes) * ratio))
        db.add_agent(con, id, method, league.CORE, model, nodes, None, "fast", parent=base["id"],
                     generation=iteration, note=f"{base['id']} + a network ({args.hidden} hidden) fitted on "
                                                f"{len(y)} positions; {nodes} nodes ({ratio:.2f}x speed)")
        retire_old(con, method)
        minutes = (time.time() - started) / 60
        db.add_progress(con, method, iteration, dict(
            iteration=iteration, base=base["id"], positions=int(len(y)), new_positions=len(samples),
            base_loss=base_loss, loss_before=before, val_loss=val_loss, floor=floor, closed=closed,
            correction_mean=float(correction.mean()), correction_max=float(correction.max()),
            speed_ratio=ratio, nodes=nodes, minutes=minutes))
        job.log(f"iteration {iteration}: base {base['id']}, {len(samples)} new positions ({len(y)} in the buffer); "
                f"validation loss {base_loss:.4f} for the base alone -> {val_loss:.4f} with the network "
                f"({closed:.0%} of the base's gap to perfect closed; floor {floor:.4f}); typical correction "
                f"{correction.mean():.2f}; {ratio:.2f}x speed, so {nodes} nodes; {id} added to the arena "
                f"({minutes:.0f} min)")
        job.beat(f"iteration {iteration}")
    job.close()


# ------------------------------------------------------------------------------- real-time tests

def realtime(args):
    """The best agents, v1 and the oracle on the real clock: does the ranking hold at 2 s/move?"""
    job = Job("realtime", args)
    con = job.con
    while not STOP[0]:
        started = time.time()
        if args.per_method:                               # the best of each method, so every method is tested
            ranked = league.leaders(con, 10**6, min_games=args.min_games)
            chosen = [a for method in league.TRAINED for a in [b for b in ranked if b["method"] == method][:args.top]]
        else:
            chosen = league.leaders(con, args.top, min_games=args.min_games)
        chosen = chosen + [db.get_agent(con, "v1")]
        twins = []
        for agent in chosen:
            twin = "v1@2s" if agent["id"] == "v1" else f"{agent['id']}@2s"
            if db.get_agent(con, twin) is None:
                db.add_agent(con, twin, agent["method"], agent["path"], agent["model"], None, None, "real",
                             parent=agent["id"], note=f"{agent['id']} on the real 2 s clock")
            twins.append(db.get_agent(con, twin))
        current = league.oracle(con)
        if current is not None and args.oracle_seconds > 0:
            twin = f"{current['id']}@{args.oracle_seconds:g}s"
            if db.get_agent(con, twin) is None:
                base = db.get_agent(con, current["parent"]) or current
                db.add_agent(con, twin, "oracle", base["path"], base["model"], None, args.oracle_seconds, "real",
                             parent=current["id"], status="oracle",
                             note=f"{current['parent']} with {args.oracle_seconds:g} s per move")
            twins.append(db.get_agent(con, twin))
        tasks = [job.pair_task(twins[i], twins[j]) for i in range(len(twins)) for j in range(i + 1, len(twins))
                 for _ in range(args.pairs)]
        job.log(f"real-time round: {', '.join(t['id'] for t in twins)}; {len(tasks) * 2} games at 2 s per move")
        results = job.run(tasks, "real", every=1, label="real-time: ")
        if STOP[0]:
            break
        summary = {}
        for r in results:
            for g in r["games"]:
                for seat, who in ((1, g["p1"]), (2, g["p2"])):
                    s = summary.setdefault(who, dict(games=0, points=0.0, slowest=0.0, strikes=0))
                    s["games"] += 1
                    s["points"] += 1.0 if g["winner"] == seat else 0.5 if g["winner"] == 0 else 0.0
                    s["slowest"] = max(s["slowest"], g["slowest"][seat])
                    s["strikes"] += g["strikes"][seat]
        minutes = (time.time() - started) / 60
        db.add_progress(con, "realtime", int(time.time()), dict(summary=summary, minutes=minutes))
        for who, s in summary.items():
            if s["strikes"] or (s["slowest"] > 1.9 and not who.endswith(f"@{args.oracle_seconds:g}s")):
                job.log(f"{who}: {s['strikes']} strikes, slowest move {s['slowest']:.2f} s", "warning")
        job.log(f"real-time round done in {minutes:.0f} min: " + ", ".join(
            f"{who} {s['points']:.1f}/{s['games']}" for who, s in sorted(summary.items(), key=lambda kv: -kv[1]['points'])))
        if args.once or STOP[0]:
            break
        job.beat(f"next round in {args.every} min")
        wake = time.time() + args.every * 60
        while time.time() < wake and not STOP[0]:
            time.sleep(5)
    job.close()


# ------------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="job", required=True)

    def common(p, workers):
        p.add_argument("--workers", type=int, default=workers)
        p.add_argument("--nodes", type=int, default=20000, help="nodes per move in the fast pool")
        p.add_argument("--opening", default="2-4", help="random plies before the agents play")
        p.add_argument("--seed", type=int, default=None)
        return p

    p = common(sub.add_parser("arena"), 5)
    p.add_argument("--oracle-minutes", type=float, default=60, help="how often to check for a new oracle")
    p.add_argument("--oracle-factor", type=int, default=5, help="the oracle gets this many times the nodes")
    p = common(sub.add_parser("spsa"), 7)
    p.add_argument("--horizon", type=int, default=6000, help="pairs until the steps reach their final size")
    p.add_argument("--c", type=float, default=0.15, help="perturbation as a fraction of each number")
    p.add_argument("--r", type=float, default=0.04, help="learning rate")
    p.add_argument("--fixed", default="line_2", help="the number kept fixed as the unit")
    p.add_argument("--self-ratio", type=float, default=0.5, help="share of steps where + plays - directly")
    p.add_argument("--checkpoint-every", type=int, default=500, help="pairs between arena checkpoints")
    p = common(sub.add_parser("evolve"), 8)
    p.add_argument("--pop", type=int, default=10)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--games-per-pair", type=int, default=100, help="games between each two members")
    p.add_argument("--league-pairs", type=int, default=5, help="pairs against each league opponent")
    p.add_argument("--generations", type=int, default=0, help="0: until stopped")
    p.add_argument("--sigma", type=float, default=0.2, help="mutation size, as a fraction of each number")
    p.add_argument("--fixed", default="line_2")
    p = common(sub.add_parser("gradient"), 6)
    p.add_argument("--games-per-iter", type=int, default=600)
    p.add_argument("--self-ratio", type=float, default=0.3)
    p.add_argument("--buffer-iters", type=int, default=6, help="iterations of positions kept for fitting")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--l2-w", type=float, default=1e-5)
    p.add_argument("--l2-u", type=float, default=1e-4)
    p.add_argument("--scale", type=float, default=20.0, help="K in P(win) = sigmoid(eval / K)")
    p.add_argument("--lam", type=float, default=0.75,
                   help="share of the target from the search score (the rest from the game result)")
    for name in ("nn-spsa", "nn-grad"):
        p = common(sub.add_parser(name), 4)
        p.add_argument("--hidden", type=int, default=32, help="hidden units of the network")
        p.add_argument("--games-per-iter", type=int, default=400)
        p.add_argument("--self-ratio", type=float, default=0.3)
        p.add_argument("--buffer-iters", type=int, default=8, help="iterations of positions kept, per job")
        p.add_argument("--epochs", type=int, default=4)
        p.add_argument("--lr", type=float, default=0.003)
        p.add_argument("--l2", type=float, default=1e-4)
        p.add_argument("--scale", type=float, default=20.0, help="K in P(win) = sigmoid(eval / K)")
        p.add_argument("--lam", type=float, default=0.75, help="share of the target from the search score")
        p.add_argument("--min-games", type=int, default=100, help="games a base agent needs to be picked")
    p = common(sub.add_parser("realtime"), 4)
    p.add_argument("--top", type=int, default=4, help="how many leaders to test")
    p.add_argument("--pairs", type=int, default=2, help="game pairs per pairing")
    p.add_argument("--per-method", action="store_true", help="--top best of each method instead of overall")
    p.add_argument("--min-games", type=int, default=100, help="fast-pool games an agent needs to be picked")
    p.add_argument("--oracle-seconds", type=float, default=10)
    p.add_argument("--every", type=float, default=180, help="minutes between rounds")
    p.add_argument("--once", action="store_true")
    import testing
    testing.add_parsers(sub, common)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    run = dict(arena=arena, spsa=spsa, evolve=evolve, gradient=gradient, realtime=realtime,
               **{"nn-spsa": network, "nn-grad": network},
               **{"test-fast": lambda a: testing.testing(a, sys.modules[__name__]),
                  "test-real": lambda a: testing.testing(a, sys.modules[__name__])})[args.job]
    try:
        run(args)
    except Exception:
        con = db.connect()
        db.log(con, args.job, "crashed:\n" + traceback.format_exc(), "error")
        db.job_heartbeat(con, args.job, "crashed", "crashed")
        raise


if __name__ == "__main__":
    main()
