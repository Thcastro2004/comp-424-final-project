"""The training ground's memory: one SQLite file with every agent, every game, every log line.

  agents     every agent ever made: its method, model (weights, style, pattern table), budget, status
  games      every game played, with who was player 1 and 2 and the result
  progress   one row per step of each job (SPSA weights, evolution generations, gradient losses,
             rating snapshots), for the charts on the dashboard
  logs       readable messages from the jobs
  jobs       the jobs that are running or ran, with their process id and a heartbeat

Ratings are not stored: they are fitted from all the games of a pool whenever they are needed
(see `ratings`). A pool is a set of agents that play under the same kind of budget:
  fast   a fixed number of nodes per move (training)
  real   the real 2-second clock (and the 10-second oracle)

The location can be moved with the environment variable GG_RESULTS (used by the smoke tests).
"""
import json
import math
import os
import sqlite3
import time

import numpy as np

import gg

RESULTS = os.environ.get("GG_RESULTS", os.path.join(gg.ROOT, "training", "results"))
DB_PATH = os.path.join(RESULTS, "ground.db")
MODELS = os.path.join(RESULTS, "models")
LOGS = os.path.join(RESULTS, "logs")
ANCHOR = {"fast": "v1", "real": "v1@2s"}      # the agent fixed at 1000 Elo in each pool
ANCHOR_ELO = 1000.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY, method TEXT, path TEXT, model TEXT, nodes INTEGER, movetime REAL,
    pool TEXT, parent TEXT, generation INTEGER, status TEXT, created REAL, note TEXT);
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY, t REAL, pool TEXT, p1 TEXT, p2 TEXT, result REAL, cell INTEGER,
    removed INTEGER, opening INTEGER, plies INTEGER, reason TEXT, job TEXT,
    strikes1 INTEGER, strikes2 INTEGER, slow1 REAL, slow2 REAL);
CREATE INDEX IF NOT EXISTS games_pool ON games (pool);
CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, t REAL, job TEXT, step INTEGER, data TEXT);
CREATE INDEX IF NOT EXISTS progress_job ON progress (job, step);
CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY, t REAL, job TEXT, level TEXT, msg TEXT);
CREATE TABLE IF NOT EXISTS jobs (
    name TEXT PRIMARY KEY, pid INTEGER, status TEXT, started REAL, heartbeat REAL, args TEXT, info TEXT);
"""


def connect():
    """Return a connection, creating the folders and tables the first time."""
    for folder in (RESULTS, MODELS, LOGS):
        os.makedirs(folder, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    return con


# ------------------------------------------------------------------------------- agents

def add_agent(con, id, method, path, model=None, nodes=None, movetime=None, pool="fast", parent=None,
              generation=None, status="active", note=""):
    """Register an agent, or update its status and note if it exists. `path` is relative to the
    repository root. model: {"weights": {...}, "style": {...}, "patterns": "models/x.npy"}."""
    con.execute(
        "INSERT INTO agents (id, method, path, model, nodes, movetime, pool, parent, generation, status,"
        " created, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status,"
        " note=CASE WHEN excluded.note != '' THEN excluded.note ELSE agents.note END",
        (id, method, path, json.dumps(model or {}), nodes, movetime, pool, parent, generation, status,
         time.time(), note))
    con.commit()


def set_status(con, id, status):
    con.execute("UPDATE agents SET status=? WHERE id=?", (status, id))
    con.commit()


def get_agent(con, id):
    """Return the agent as a dict (model decoded), or None."""
    row = con.execute("SELECT * FROM agents WHERE id=?", (id,)).fetchone()
    return _agent(row) if row else None


def list_agents(con, pool=None, statuses=None, method=None):
    query, args = "SELECT * FROM agents WHERE 1=1", []
    if pool:
        query, args = query + " AND pool=?", args + [pool]
    if method:
        query, args = query + " AND method=?", args + [method]
    if statuses:
        query += f" AND status IN ({','.join('?' * len(statuses))})"
        args += list(statuses)
    return [_agent(r) for r in con.execute(query + " ORDER BY created", args)]


def _agent(row):
    agent = dict(row)
    agent["model"] = json.loads(agent["model"] or "{}")
    return agent


def engine(agent):
    """Return the gg.Engine that plays as this agent."""
    model = agent["model"]
    patterns, net = model.get("patterns"), model.get("net")
    if patterns and not os.path.isabs(patterns):
        patterns = os.path.join(RESULTS, patterns)
    if net and not os.path.isabs(net):
        net = os.path.join(RESULTS, net)
    return gg.Engine(os.path.join(gg.ROOT, agent["path"]), model.get("weights"), agent["nodes"],
                     agent["movetime"], agent["id"], model.get("style"), patterns, net)


def next_number(con, prefix):
    """Return 1 + the largest number used in ids like '<prefix>0042'."""
    rows = con.execute("SELECT id FROM agents WHERE id LIKE ?", (prefix + "%",)).fetchall()
    numbers = [int(r[0][len(prefix):]) for r in rows if r[0][len(prefix):].isdigit()]
    return max(numbers, default=0) + 1


# ------------------------------------------------------------------------------- games, logs

def add_games(con, pool, job, games):
    """Store games: dicts with p1, p2 (agent ids), winner (0, 1, 2) and the fields of gg.play_game."""
    now = time.time()
    con.executemany(
        "INSERT INTO games (t, pool, p1, p2, result, cell, removed, opening, plies, reason, job, strikes1,"
        " strikes2, slow1, slow2) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(now, pool, g["p1"], g["p2"], 1.0 if g["winner"] == 1 else 0.5 if g["winner"] == 0 else 0.0,
          g["cell"], g["removed"], g["opening"], g["plies"], g["reason"], job, g["strikes"][1],
          g["strikes"][2], g["slowest"][1], g["slowest"][2]) for g in games])
    con.commit()


def log(con, job, msg, level="info"):
    """Write a log line to the database and to the job's own output."""
    con.execute("INSERT INTO logs (t, job, level, msg) VALUES (?,?,?,?)", (time.time(), job, level, msg))
    con.commit()
    print(time.strftime("%H:%M:%S"), f"[{job}]", msg, flush=True)


def add_progress(con, job, step, data):
    con.execute("INSERT INTO progress (t, job, step, data) VALUES (?,?,?,?)",
                (time.time(), job, step, json.dumps(data)))
    con.commit()


def last_progress(con, job):
    row = con.execute("SELECT * FROM progress WHERE job=? ORDER BY id DESC LIMIT 1", (job,)).fetchone()
    return (row["step"], json.loads(row["data"])) if row else (None, None)


def job_started(con, name, args):
    con.execute("INSERT INTO jobs (name, pid, status, started, heartbeat, args, info) VALUES (?,?,?,?,?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET pid=excluded.pid, status=excluded.status,"
                " started=excluded.started, heartbeat=excluded.heartbeat, args=excluded.args, info=''",
                (name, os.getpid(), "running", time.time(), time.time(), json.dumps(args), ""))
    con.commit()


def job_heartbeat(con, name, info, status="running"):
    con.execute("UPDATE jobs SET heartbeat=?, info=?, status=? WHERE name=?", (time.time(), info, status, name))
    con.commit()


# ------------------------------------------------------------------------------- ratings

def fit_ratings(results, anchor=None, prior_games=2.0):
    """Fit Elo ratings to game results with the Bradley-Terry model (the model behind Elo).

    results: list of (player 1 id, player 2 id, score of player 1: 1, 0.5 or 0[, number of games]).
    Unlike the game-by-game chess update, this uses all games at once, so the order of the games
    does not matter. Each agent also gets `prior_games` virtual draws against a 1000-rated
    opponent, which keeps agents with few games near the middle until they have played more.
    Returns {id: (elo, standard error, games, score)}, with `anchor` at 1000 if it played.
    """
    ids = sorted({r[0] for r in results} | {r[1] for r in results})
    if not ids:
        return {}
    index = {a: i for i, a in enumerate(ids)}
    n = len(ids)
    games = np.zeros((n, n))
    wins = np.zeros(n)
    for r in results:
        i, j, s, c = index[r[0]], index[r[1]], r[2], (r[3] if len(r) > 3 else 1)
        games[i, j] += c
        games[j, i] += c
        wins[i] += s * c
        wins[j] += (1 - s) * c
    played = games.sum(1)
    gamma = np.ones(n)
    for _ in range(2000):                              # minorization-maximization (Hunter, 2004)
        denom = (games / (gamma[:, None] + gamma[None, :])).sum(1) + prior_games / (gamma + 1.0)
        new = (wins + prior_games / 2) / denom
        new /= math.exp(np.log(new).mean())
        if np.max(np.abs(np.log(new) - np.log(gamma))) < 1e-7:
            gamma = new
            break
        gamma = new
    elo = 400 * np.log10(gamma)
    shift = ANCHOR_ELO - (elo[index[anchor]] if anchor in index else elo.mean())
    elo += shift
    p = gamma[:, None] / (gamma[:, None] + gamma[None, :])
    info = (games * p * (1 - p)).sum(1) + prior_games * (gamma / (gamma + 1)) * (1 / (gamma + 1))
    se = 400 / math.log(10) / np.sqrt(info)
    return {a: (float(elo[i]), float(se[i]), int(played[i]), float(wins[i] / played[i]) if played[i] else 0.5)
            for a, i in index.items()}


def ratings(con, pool):
    """Return the ratings of every agent that played in the pool, plus W/D/L counts."""
    rows = con.execute("SELECT p1, p2, result, COUNT(*) AS n FROM games WHERE pool=? GROUP BY p1, p2, result",
                       (pool,)).fetchall()
    results, wdl = [], {}
    for r in rows:
        results.append((r["p1"], r["p2"], r["result"], r["n"]))
        for who, score in ((r["p1"], r["result"]), (r["p2"], 1 - r["result"])):
            w, d, l = wdl.get(who, (0, 0, 0))
            wdl[who] = (w + r["n"] * (score == 1), d + r["n"] * (score == 0.5), l + r["n"] * (score == 0))
    fitted = fit_ratings(results, ANCHOR.get(pool))
    return {a: dict(elo=e, se=s, games=g, score=sc, wins=wdl[a][0], draws=wdl[a][1], losses=wdl[a][2])
            for a, (e, s, g, sc) in fitted.items()}
