"""The dashboard: a small local website to follow the training and start or stop jobs.

  env/bin/python training/server.py            then open http://127.0.0.1:8426
  env/bin/python training/server.py --port 9000

It only listens on this computer (127.0.0.1). The page reads JSON from /api/* every few seconds.
"""
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db
import openings
import pipeline
import testing

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
METHODS = ("spsa", "evolution", "gradient", "nn-spsa", "nn-grad", "oracle")
# Options the dashboard may pass to a job, with their type (anything else is refused).
OPTIONS = {
    openings.JOB: openings.OPTIONS,
    "arena": {"nodes": int, "oracle-minutes": float, "oracle-factor": int},
    "spsa": {"nodes": int, "self-ratio": float, "checkpoint-every": int, "horizon": int},
    "evolve": {"nodes": int, "pop": int, "keep": int, "games-per-pair": int, "league-pairs": int,
               "sigma": float, "generations": int},
    "gradient": {"nodes": int, "games-per-iter": int, "epochs": int, "buffer-iters": int, "lam": float},
    "realtime": {"top": int, "pairs": int, "every": float, "oracle-seconds": float, "once": bool,
                 "per-method": bool, "min-games": int},
    "nn-spsa": {"nodes": int, "hidden": int, "games-per-iter": int, "epochs": int, "buffer-iters": int, "lam": float},
    "nn-grad": {"nodes": int, "hidden": int, "games-per-iter": int, "epochs": int, "buffer-iters": int, "lam": float},
    "test-fast": {"new": bool, "games": int, "latest": int, "nodes": int, "workers": int, "roster": str},
    "test-real": {"new": bool, "games": int, "top": int, "workers": int, "roster": str},
}
_CACHE = {}


def cached(key, seconds, compute):
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < seconds:
        return hit[1]
    value = compute()
    _CACHE[key] = (time.time(), value)
    return value


def thin(rows, limit=300):
    """Keep at most `limit` rows, evenly spread, always with the last one."""
    if len(rows) <= limit:
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit - 1)] + [rows[-1]]


# ------------------------------------------------------------------------------- API

def api_state(con, q):
    counts = {r["pool"]: r["n"] for r in con.execute("SELECT pool, COUNT(*) AS n FROM games GROUP BY pool")}
    agents = con.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
    last = con.execute("SELECT MAX(t) FROM games").fetchone()[0]
    return dict(jobs=pipeline.status(), games=counts, agents=agents, last_game=last, now=time.time(),
                options={k: {o: t.__name__ for o, t in v.items()} for k, v in OPTIONS.items()})


def api_leaderboard(con, q):
    pool = q.get("pool", "fast")
    show_all = q.get("all") == "1"
    ratings = cached(f"ratings-{pool}", 15, lambda: db.ratings(db.connect(), pool))
    rows = []
    for agent in db.list_agents(con, pool):
        if not show_all and agent["status"] == "retired":
            continue
        r = ratings.get(agent["id"])
        rows.append(dict(id=agent["id"], method=agent["method"], status=agent["status"], parent=agent["parent"],
                         generation=agent["generation"], note=agent["note"], nodes=agent["nodes"],
                         movetime=agent["movetime"], created=agent["created"], model=agent["model"],
                         elo=r["elo"] if r else None, se=r["se"] if r else None, games=r["games"] if r else 0,
                         score=r["score"] if r else None, wins=r["wins"] if r else 0,
                         draws=r["draws"] if r else 0, losses=r["losses"] if r else 0))
    rows.sort(key=lambda a: -(a["elo"] if a["elo"] is not None else -1e9))
    return rows


def api_progress(con, q):
    job = q.get("job", "")
    rows = [dict(t=r["t"], step=r["step"], data=json.loads(r["data"]))
            for r in con.execute("SELECT t, step, data FROM progress WHERE job=? ORDER BY id", (job,))]
    return thin(rows, int(q.get("limit", 300)))


def api_elo_history(con, q):
    """Return the best Elo of each method at every rating snapshot of the pool."""
    pool = q.get("pool", "fast")
    methods = {r["id"]: r["method"] for r in con.execute("SELECT id, method FROM agents WHERE pool=?", (pool,))}
    points = []
    for r in con.execute("SELECT t, data FROM progress WHERE job=? ORDER BY id", (f"ratings-{pool}",)):
        best = {}
        for id, (elo, se, games) in json.loads(r["data"]).items():
            method = methods.get(id)
            if method in METHODS and games >= 50:
                if elo > best.get(method, (-1e9,))[0]:
                    best[method] = (elo, id)
        points.append(dict(t=r["t"], best={m: [round(v[0], 1), v[1]] for m, v in best.items()}))
    return thin(points, 400)


def api_logs(con, q):
    job, limit = q.get("job"), min(int(q.get("limit", 200)), 1000)
    if job:
        rows = con.execute("SELECT * FROM logs WHERE job=? ORDER BY id DESC LIMIT ?", (job, limit))
    else:
        rows = con.execute("SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]


def api_games(con, q):
    """Newest games first. Filters: pool, job, reason, player and vs (parts of agent ids), result
    (draw, decisive, p1, p2, or win / loss as seen by `player`)."""
    limit = min(int(q.get("limit", 40)), 500)
    where, params = [], []
    for column in ("pool", "job", "reason"):
        if q.get(column):
            where.append(f"{column}=?")
            params.append(q[column])
    player, vs = q.get("player", "").strip(), q.get("vs", "").strip()
    me, other = f"%{player}%", f"%{vs}%"
    if player and vs:
        where.append("((p1 LIKE ? AND p2 LIKE ?) OR (p2 LIKE ? AND p1 LIKE ?))")
        params += [me, other, me, other]
    elif player or vs:
        where.append("(p1 LIKE ? OR p2 LIKE ?)")
        params += [me if player else other] * 2
    result = q.get("result", "")
    if result == "draw":
        where.append("result=0.5")
    elif result == "decisive":
        where.append("result!=0.5")
    elif result in ("p1", "p2"):
        where.append("result=?")
        params.append(1.0 if result == "p1" else 0.0)
    elif result in ("win", "loss") and player:
        where.append("((p1 LIKE ? AND result=?) OR (p2 LIKE ? AND result=?))")
        params += [me, 1.0 if result == "win" else 0.0, me, 0.0 if result == "win" else 1.0]
    sql = "SELECT * FROM games" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id DESC LIMIT ?"
    return [dict(r) for r in con.execute(sql, (*params, limit))]


def core_defaults():
    """Return v1's weights and style (the defaults of core_agent.py), read once."""
    if "core" not in _CACHE:
        import gg
        import league
        module = gg.load_version(os.path.join(gg.ROOT, league.CORE))
        _CACHE["core"] = (0, (dict(module.WEIGHTS), dict(module.STYLE)))
    return _CACHE["core"][1]


METHOD_TEXT = {
    "spsa": "SPSA keeps one set of numbers and, after every game pair between a slightly raised and a "
            "slightly lowered copy (or both against the same league opponent), moves every number a little "
            "toward the copy that scored better. This agent is a snapshot of those numbers.",
    "evolution": "Evolution: each generation, a population plays a round robin and games against the league; "
                 "the best survive and the rest are replaced by children that take each number from one of two "
                 "parents, plus a little random noise.",
    "gradient": "Gradient descent: positions from its games are recorded with what the search thought of them "
                "and how the game ended; the weights and a value for every pattern of 4 cells in a line are "
                "fitted so that the evaluation predicts that (logistic regression, Adam, numpy only).",
    "nn-spsa": "A small neural network on top of the best SPSA agent: positions from its games are recorded "
               "as raw boards, and the network (136 inputs, one hidden layer) learns to correct what that agent's "
               "evaluation gets wrong. Its node budget is cut by how much slower the network makes it.",
    "nn-grad": "A small neural network on top of the best gradient agent (weights + pattern table): it learns "
               "to correct that agent's evaluation from raw positions. Its node budget is cut by how much "
               "slower the network makes it.",
    "oracle": "The oracle is the best agent at the time it was chosen, given 5x the nodes in the fast pool "
              "(10 s per move on the real clock). The others are measured against it.",
    "league": "A fixed opponent of the league: every trained agent is scored against these, so that no method "
              "wins by learning the habits of one opponent.",
    "anchor": "The reference: the agent of Nov 27, fixed at 1000 Elo so ratings mean the same thing over time.",
}


def lineage(con, agent, depth=8):
    """Return the chain of ancestors: [(id, method, note)], nearest first."""
    chain, current = [], agent
    for _ in range(depth):
        parent = current.get("parent")
        if not parent:
            break
        first = parent.split(" x ")[0]
        row = db.get_agent(con, first)
        chain.append(dict(id=parent, method=row["method"] if row else "", note=row["note"] if row else ""))
        if row is None:
            break
        current = row
    return chain


def training_info(con, agent):
    """Return what the agent's job recorded about it."""
    method, step = agent["method"], agent["generation"]
    if method == "spsa" and step is not None:
        row = con.execute("SELECT data FROM progress WHERE job='spsa' AND step<=? ORDER BY step DESC LIMIT 1",
                          (step,)).fetchone()
        return dict(kind="spsa", pairs=step, recent=json.loads(row["data"]) if row else None)
    if method == "evolution":
        rounds = []
        for r in con.execute("SELECT step, data FROM progress WHERE job='evolve' ORDER BY step"):
            data = json.loads(r["data"])
            for rank, m in enumerate(data["members"], 1):
                if m["id"] == agent["id"]:
                    rounds.append(dict(generation=data["generation"], rank=rank, of=len(data["members"]),
                                       elo=m["elo"], se=m["se"], score=m["score"],
                                       kept=agent["id"] in data["survivors"]))
        return dict(kind="evolution", born=step, rounds=rounds)
    if method == "gradient" and step:
        row = con.execute("SELECT data FROM progress WHERE job='gradient' AND step=?", (step,)).fetchone()
        return dict(kind="gradient", iteration=step, fit=json.loads(row["data"]) if row else None)
    return None


def api_agent(con, q):
    agent = db.get_agent(con, q.get("id", ""))
    if agent is None:
        return None
    id = agent["id"]
    rows = con.execute(
        "SELECT CASE WHEN p1=? THEN p2 ELSE p1 END AS opp, COUNT(*) AS n,"
        " SUM(CASE WHEN p1=? THEN result ELSE 1 - result END) AS points,"
        " SUM(CASE WHEN result=0.5 THEN 1 ELSE 0 END) AS draws FROM games WHERE p1=? OR p2=?"
        " GROUP BY opp ORDER BY n DESC", (id,) * 4)
    agent["record"] = [dict(r) for r in rows]
    agent["recent"] = [dict(r) for r in con.execute(
        "SELECT t, p1, p2, result, plies, reason, cell, removed FROM games WHERE p1=? OR p2=? ORDER BY id DESC LIMIT 15",
        (id, id))]
    ratings = cached(f"ratings-{agent['pool']}", 15, lambda: db.ratings(db.connect(), agent["pool"]))
    agent["rating"] = ratings.get(id)
    agent["history"] = [[r["t"], *json.loads(r["data"])[id]] for r in con.execute(
        "SELECT t, data FROM progress WHERE job=? ORDER BY id", (f"ratings-{agent['pool']}",))
        if f'"{id}"' in r["data"]]
    agent["lineage"] = lineage(con, agent)
    agent["children"] = [r[0] for r in con.execute(
        "SELECT id FROM agents WHERE parent=? OR parent LIKE ? OR parent LIKE ? ORDER BY created",
        (id, f"{id} x %", f"% x {id}"))]
    agent["explain"] = METHOD_TEXT.get(agent["method"], "")
    agent["training"] = training_info(con, agent)
    weights, style = core_defaults()
    agent["defaults"] = dict(weights=weights, style=style)
    return agent


def summarize_run(con, run):
    """Return a run's standings: ratings, results against the bots and the trained agents, the
    score matrix, progress, and the move-time checks (real clock)."""
    ratings = testing.fit(con, run)
    roster = run["roster"]
    bots = {a for a in roster if a.split("@")[0] in testing.BOTS}
    cells, rows = {}, {a: dict(id=a, bot=a in bots) for a in roster}
    for r in con.execute("SELECT p1, p2, result, COUNT(*) AS n, SUM(strikes1) AS s1, SUM(strikes2) AS s2,"
                         " MAX(slow1) AS w1, MAX(slow2) AS w2 FROM games WHERE pool=? GROUP BY p1, p2, result",
                         (run["pool"],)):
        for me, other, score, strikes, slow in ((r["p1"], r["p2"], r["result"], r["s1"], r["w1"]),
                                               (r["p2"], r["p1"], 1 - r["result"], r["s2"], r["w2"])):
            c = cells.setdefault(me, {}).setdefault(other, [0, 0, 0])
            c[0 if score == 1 else 1 if score == 0.5 else 2] += r["n"]
            row = rows.get(me)
            if row is None:
                continue
            group = "vs_bots" if other in bots else "vs_trained"
            g = row.setdefault(group, [0, 0, 0])
            g[0 if score == 1 else 1 if score == 0.5 else 2] += r["n"]
            row["strikes"] = row.get("strikes", 0) + (strikes or 0)
            row["slowest"] = max(row.get("slowest", 0.0), slow or 0.0)
    for a, row in rows.items():
        agent = db.get_agent(con, a)
        row["method"] = agent["method"] if agent else ""
        row["parent"] = agent["parent"] if agent else None
        row.update(ratings.get(a, {}))
    per_pair = run["games"] // 2
    done = testing.pairs_done(con, run["pool"])
    pairs = testing.pairings(roster)
    played = sum(min(done.get(tuple(sorted(p)), 0), per_pair) for p in pairs)
    t = con.execute("SELECT MIN(t), MAX(t), COUNT(*) FROM games WHERE pool=?", (run["pool"],)).fetchone()
    return dict(run=run, rows=sorted(rows.values(), key=lambda r: -r.get("elo", -1e9)), matrix=cells,
                games_done=played * 2, games_total=len(pairs) * per_pair * 2,
                rounds_done=min((done.get(tuple(sorted(p)), 0) for p in pairs), default=0),
                first=t[0], last=t[1])


def api_testing(con, q):
    out = dict(jobs=pipeline.status(pipeline.TEST_JOBS),
               training=[j for j, s in pipeline.status().items() if s["running"]],
               runs={j: [dict(run=r["run"], pool=r["pool"], n=len(r["roster"]), games=r["games"], created=r.get("created"))
                         for r in testing.runs(con, j)] for j in pipeline.TEST_JOBS},
               options={k: {o: t.__name__ for o, t in OPTIONS[k].items()} for k in pipeline.TEST_JOBS},
               cpus=os.cpu_count())
    for job in pipeline.TEST_JOBS:
        found = testing.runs(con, job)
        wanted = q.get(f"{job}-run")
        run = next((r for r in found if str(r["run"]) == wanted), found[-1] if found else None)
        out[job] = cached(f"test-{job}-{run['run']}", 5, lambda: summarize_run(con, run)) if run else None
    fast = testing.runs(con, "test-fast")
    out["real_default"] = (testing.ranked(con, fast[-1])[:4] + list(testing.BOTS)) if fast else []
    return out


GET = {"/api/testing": api_testing, "/api/state": api_state, "/api/leaderboard": api_leaderboard, "/api/progress": api_progress,
       "/api/elo_history": api_elo_history, "/api/logs": api_logs, "/api/games": api_games,
       "/api/agent": api_agent, "/api/openings": openings.api}


def post_job(body):
    action, job = body.get("action"), body.get("job")
    jobs = [j for j in pipeline.JOBS if pipeline.SHARE[j] or action == "stop"] if job == "all" else [job]
    if action not in ("start", "stop") or any(j not in pipeline.JOBS + pipeline.MANUAL_JOBS for j in jobs):
        return {"error": "bad request"}, 400
    messages = []
    for j in jobs:
        if action == "stop":
            messages.append(pipeline.stop(j))
            continue
        extra = []
        for name, value in (body.get("options") or {}).items():
            kind = OPTIONS.get(j, {}).get(name)
            if kind is None or value in ("", None):
                continue
            if kind is bool:
                if value:
                    extra.append(f"--{name}")
                continue
            try:
                extra += [f"--{name}", str(kind(value))]
            except (TypeError, ValueError):
                return {"error": f"{name} must be a {kind.__name__}"}, 400
        messages.append(pipeline.start(j, extra))
    return {"messages": messages}, 200


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json", filename=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        page = {"/": "index.html", "/index.html": "index.html", "/testing": "testing.html",
                "/openings": "openings.html"}.get(url.path)
        if page:
            with open(os.path.join(WEB, page), "rb") as f:
                return self.send(200, f.read(), "text/html; charset=utf-8")
        handler = GET.get(url.path)
        if handler is None and url.path != "/api/openings/export":
            return self.send(404, {"error": "not found"})
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        con = db.connect()
        try:
            if url.path == "/api/openings/export":
                filename, data = openings.export_book(con, q)
                self.send(200, data, "application/json" if filename.endswith(".json") else "text/plain", filename)
            else:
                self.send(200, handler(con, q))
        except ValueError as exc:
            self.send(400, {"error": str(exc)})
        except Exception as exc:                          # keep the dashboard up whatever happens
            self.send(500, {"error": str(exc)})
        finally:
            con.close()

    def do_POST(self):
        if urlparse(self.path).path != "/api/job":
            return self.send(404, {"error": "not found"})
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            return self.send(403, {"error": "cross-origin request refused"})
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad json"})
        result, code = post_job(body)
        self.send(code, result)

    def log_message(self, fmt, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8426)
    args = parser.parse_args()
    db.connect().close()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"dashboard on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
