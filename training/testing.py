"""The testing arena: a fixed roster where every pairing plays the same number of games.

The arena job rates agents as they appear, so some play far more games than others, against
different opponents. Here a run freezes a roster once and plays a balanced round robin:

  test-fast  the 3 latest checkpoints of spsa, gradient, nn-spsa and nn-grad, plus v1, sloppy,
             shallow and greedy, at the fast-pool node budget (the network agents keep their
             smaller budget, as in the arena)
  test-real  a roster you pick (by default the 4 best trained agents of the last fast run plus
             the same 4 bots) on the real 2 s clock

Games are played in rounds: in round k every pairing plays one game pair (both seats) from the
same start and opening, so at any moment every pairing has played the same number of pairs (to
within one), and every agent has faced the same positions. Stopping and starting again resumes
the run; --new freezes a new roster; a larger --games extends the run.

Each run has its own pool (test-fast-1, test-real-2, ...), so its ratings use only its own games.

  env/bin/python training/jobs.py test-fast --workers 30 --new
  env/bin/python training/jobs.py test-real --workers 30 --new --games 40
  env/bin/python training/jobs.py test-real --roster grad-0043,spsa-032000,v1,greedy --new
"""
import json
import random
import time

import db
import gg

TYPES = ("spsa", "gradient", "nn-spsa", "nn-grad")
BOTS = ("v1", "sloppy", "shallow", "greedy")
FAST_NODES = 20000                   # the budget the fast-pool agents were registered with


# ------------------------------------------------------------------------------- runs

def runs(con, job):
    """Return the runs of a job, oldest first: dicts with run, pool, roster, games, seed, ..."""
    found = {}
    for r in con.execute("SELECT step, data FROM progress WHERE job=? ORDER BY id", (job,)):
        found[r["step"]] = dict(json.loads(r["data"]), run=r["step"])       # the newest row of a run wins
    return [found[k] for k in sorted(found)]


def save_run(con, job, run):
    db.add_progress(con, job, run["run"], {k: v for k, v in run.items() if k != "run"})


def fast_roster(con, latest):
    """Return the ids of the `latest` newest checkpoints of each trained type, then the bots."""
    roster = []
    for method in TYPES:
        made = [a for a in db.list_agents(con, "fast", method=method) if a["status"] != "oracle"]
        roster += [a["id"] for a in made[-latest:]]
    return roster + list(BOTS)


def ranked(con, run):
    """Return the trained agents of a run, best first by Elo."""
    ratings = fit(con, run)
    trained = [a for a in run["roster"] if a not in BOTS and not a.split("@")[0] in BOTS]
    return sorted(trained, key=lambda a: -ratings.get(a, {}).get("elo", -1e9))


def real_twin(con, id):
    """Return the id of the agent that plays as `id` on the real clock, creating it if needed."""
    base_id = id[:-3] if id.endswith("@2s") else id
    twin = f"{base_id}@2s"
    if db.get_agent(con, twin) is None:
        base = db.get_agent(con, base_id)
        if base is None:
            raise ValueError(f"unknown agent {base_id}")
        db.add_agent(con, twin, base["method"], base["path"], base["model"], None, None, "test-real",
                     parent=base_id, status="test",
                     note=f"{base_id} on the real 2 s clock (testing arena)")
    return twin


def fit(con, run):
    """Return the ratings of a run's pool, anchored on v1 if it plays."""
    rows = con.execute("SELECT p1, p2, result, COUNT(*) AS n FROM games WHERE pool=? GROUP BY p1, p2, result",
                       (run["pool"],)).fetchall()
    anchor = next((a for a in run["roster"] if a.split("@")[0] == "v1"), None)
    fitted = db.fit_ratings([(r["p1"], r["p2"], r["result"], r["n"]) for r in rows], anchor)
    return {a: dict(elo=e, se=s, games=g, score=sc) for a, (e, s, g, sc) in fitted.items()}


def pairs_done(con, pool):
    """Return {(a, b) sorted: game pairs played} in a pool (each pair is two stored games)."""
    done = {}
    for r in con.execute("SELECT p1, p2, COUNT(*) AS n FROM games WHERE pool=? GROUP BY p1, p2", (pool,)):
        key = tuple(sorted((r["p1"], r["p2"])))
        done[key] = done.get(key, 0) + r["n"]
    return {k: v // 2 for k, v in done.items()}


def pairings(roster):
    return [(roster[i], roster[j]) for i in range(len(roster)) for j in range(i + 1, len(roster))]


def schedule(run, done, lo, hi):
    """Return the remaining pair tasks, round by round. Round k gives every pairing the same start
    and opening, made from the run's seed, so a resumed run plays exactly what was left."""
    tasks = []
    for k in range(run["games"] // 2):
        rng = random.Random(run["seed"] * 100003 + k)
        cell, removed = gg.SETUPS[rng.randrange(len(gg.SETUPS))]
        opening = gg.random_opening(cell, removed, rng.randint(lo, hi), rng)
        seed = rng.randrange(1 << 30)
        todo = [(a, b) for a, b in pairings(run["roster"]) if done.get(tuple(sorted((a, b))), 0) <= k]
        rng.shuffle(todo)
        tasks += [dict(a=a, b=b, cell=cell, removed=removed, opening=opening, seed=seed, round=k) for a, b in todo]
    return tasks


# ------------------------------------------------------------------------------- the job

def testing(args, jobs):
    """Run or resume a testing-arena run. `jobs` is the running jobs.py module, passed in: it runs
    as __main__, so a plain `import jobs` would get a second copy whose STOP flag never changes."""
    name = args.job
    real = name == "test-real"
    job = jobs.Job(name, args)
    con = job.con
    existing = runs(con, name)
    run = existing[-1] if existing else None
    if run is None or args.new:
        if real:
            if args.roster:
                picked = [x.strip() for x in args.roster.split(",") if x.strip()]
            else:
                fast_runs = runs(con, "test-fast")
                if not fast_runs:
                    job.log("no fast run yet: give --roster or run test-fast first", "error")
                    return job.close("stopped")
                picked = ranked(con, fast_runs[-1])[:args.top] + list(BOTS)
            roster = [real_twin(con, a) for a in picked]
        else:
            roster = ([x.strip() for x in args.roster.split(",") if x.strip()] if args.roster
                      else fast_roster(con, args.latest))
            for a in roster:
                if db.get_agent(con, a) is None:
                    job.log(f"unknown agent {a}", "error")
                    return job.close("stopped")
        number = (existing[-1]["run"] + 1) if existing else 1
        run = dict(run=number, pool=f"{name}-{number}", roster=roster, games=args.games or (20 if real else 100),
                   seed=random.Random().randrange(1 << 30), nodes=None if real else args.nodes,
                   created=time.time())
        save_run(con, name, run)
        job.log(f"run {number}: {len(roster)} agents, {run['games']} games per pairing: {', '.join(roster)}")
    elif args.games and args.games > run["games"]:
        run["games"] = args.games
        save_run(con, name, run)
        job.log(f"run {run['run']} extended to {args.games} games per pairing")

    factor = (run["nodes"] or FAST_NODES) / FAST_NODES
    specs = {}
    for a in run["roster"]:
        engine = db.engine(db.get_agent(con, a))
        if engine.nodes is not None and not real:
            engine.nodes = max(1, round(engine.nodes * factor))
        specs[a] = engine.spec()
    tasks = schedule(run, pairs_done(con, run["pool"]), job.lo, job.hi)
    total_pairs = len(pairings(run["roster"])) * (run["games"] // 2)
    already = total_pairs - len(tasks)
    job.log(f"run {run['run']} ({run['pool']}): {already}/{total_pairs} pairs done, {len(tasks)} to play "
            f"on {args.workers} workers")
    work = [dict(a=specs[t["a"]], b=specs[t["b"]], a_id=t["a"], b_id=t["b"], cell=t["cell"], removed=t["removed"],
                 opening=t["opening"], seed=t["seed"], tag=t["round"]) for t in tasks]
    started, played, buffer, last_write = time.time(), 0, [], time.time()
    flush = 2 if real else 40
    for result in job.pool.imap_unordered(jobs.play_task, work):   # handed out in order
        played += 1
        buffer += result["games"]
        if len(buffer) >= flush or time.time() - last_write > 20:
            db.add_games(con, run["pool"], name, buffer)
            buffer, last_write = [], time.time()
        if played % max(1, min(args.workers, 30)) == 0 or played == len(work):
            rate = played / max(time.time() - started, 1e-9)
            left = (len(work) - played) / rate if rate else 0
            job.beat(f"run {run['run']}: {(already + played) * 2}/{total_pairs * 2} games, "
                     f"round {result['tag'] + 1}/{run['games'] // 2}, about {left / 60:.0f} min left")
        if jobs.STOP[0]:
            break
    if buffer:
        db.add_games(con, run["pool"], name, buffer)
    finished = not jobs.STOP[0]
    if finished:
        top = ", ".join(f"{a} {r['elo']:.0f}" for a, r in sorted(fit(con, run).items(), key=lambda kv: -kv[1]["elo"])[:5])
        job.log(f"run {run['run']} finished: {top}")
        db.job_heartbeat(con, name, f"run {run['run']} finished ({total_pairs * 2} games)", "finished")
        job.pool.terminate()
        return
    job.close()


def add_parsers(sub, common):
    for name, workers in (("test-fast", 30), ("test-real", 30)):
        p = common(sub.add_parser(name), workers)
        p.add_argument("--new", action="store_true", help="freeze a new roster and start a new run")
        p.add_argument("--games", type=int, default=0,
                       help="games per pairing (even; default 100 fast, 20 real); larger extends the run")
        p.add_argument("--roster", default="", help="comma-separated agent ids instead of the default roster")
        p.add_argument("--latest", type=int, default=3, help="test-fast: newest checkpoints per type")
        p.add_argument("--top", type=int, default=4, help="test-real: best trained agents of the last fast run")
