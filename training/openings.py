"""Research opening moves in both seats and serve the training explorer."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
from functools import lru_cache
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
import re
import signal
import sys
import time

import book
import db
import gg
import helpers
import numpy as np
from constants import MAX_PLIES

JOB = "opening-research"
BASELINES = ("v1_agent", "shallow_agent", "sloppy_agent", "greedy_agent")
TRAINED = ("nn_spsa_agent", "nn_grad_agent", "spsa1_agent", "spsa2_agent", "grad_agent")
OPPONENTS = BASELINES + TRAINED + ("student_agent",)
DEFAULT_POOL = BASELINES + ("nn_spsa_agent", "spsa1_agent", "grad_agent", "student_agent")
DEFAULT_OPENER_GAMES = 10
MAX_RESEARCH_PLY = 12
OPTIONS = {"workers": int, "plies": int, "positions": int, "width": int, "depth": int,
           "candidates": int, "nodes": int, "margin": float, "opponents": str, "start": str,
           "removed": int, "scope": str, "movetime": float, "frames": int,
           "games": int, "mode": str, "setups": str, "suite": str, "balanced-limit": int, "targets": str}
SCHEMA = """
CREATE TABLE IF NOT EXISTS opening_runs (
    id TEXT PRIMARY KEY, config TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS opening_positions (
    run TEXT NOT NULL, key TEXT NOT NULL, ply INTEGER NOT NULL, data TEXT NOT NULL,
    PRIMARY KEY (run, key, ply)
);
CREATE TABLE IF NOT EXISTS opening_games (
    run TEXT NOT NULL, key TEXT NOT NULL, ply INTEGER NOT NULL, move TEXT NOT NULL,
    opponent TEXT NOT NULL, frame INTEGER NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY (run, key, ply, move, opponent, frame)
);
CREATE TABLE IF NOT EXISTS opening_suites (
    id TEXT PRIMARY KEY, config TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS opening_lines (
    suite TEXT NOT NULL, key TEXT NOT NULL, ply INTEGER NOT NULL, move TEXT NOT NULL,
    spec TEXT NOT NULL, PRIMARY KEY (suite, key, ply, move)
);
CREATE TABLE IF NOT EXISTS opening_samples (
    suite TEXT NOT NULL, key TEXT NOT NULL, ply INTEGER NOT NULL, move TEXT NOT NULL,
    sample INTEGER NOT NULL, results TEXT NOT NULL, PRIMARY KEY (suite, key, ply, move, sample)
);
CREATE INDEX IF NOT EXISTS opening_samples_position ON opening_samples (key, ply);
CREATE TABLE IF NOT EXISTS opening_played (
    suite TEXT NOT NULL, key TEXT NOT NULL, ply INTEGER NOT NULL, move TEXT NOT NULL,
    opponent TEXT NOT NULL, student_moved INTEGER NOT NULL, outcome INTEGER NOT NULL,
    games INTEGER NOT NULL, PRIMARY KEY (key, ply, suite, move, opponent, student_moved, outcome)
);
"""


def setup(con):
    con.executescript(SCHEMA)


@lru_cache(maxsize=1)
def student():
    return gg.load_version(gg.STUDENT)


def geometry(cell):
    live = [line for line in helpers.LINES[4] if cell not in line]
    targets = {square for line in live for square in line if sum(square in row for row in live) == 3}
    contest = {square for line in live for square in line
               if all(any(square in row and target in row for row in live) for target in targets)}
    return live, targets, contest - targets


def position(cell, removed, prefix, allow_terminal=False, before_move=None):
    board, reserves = gg.make_start(cell, removed)
    for ply, move in enumerate(prefix):
        if before_move is not None:
            before_move(board, reserves, ply)
        helpers.execute_move(board, reserves, 1 + ply % 2, helpers.Move(*move))
        if helpers.check_endgame(board, reserves, 1 + (ply + 1) % 2, ply + 1)[0] and (
            not allow_terminal or ply + 1 < len(prefix)
        ):
            raise ValueError("The opening reaches a finished game")
    key, frame = canonical_position(student().Board(), board, reserves, len(prefix))
    return board, reserves, key, frame


def canonical_position(layout, board, reserves, ply):
    masks = layout.load(board, reserves)
    key, frame = student().get_book().canonical(masks, ply % 2, layout.obstacle, layout.totals)
    return book.keystr(key), frame


def bits_move(move):
    src, dest, size = move
    return (1 << (4 * src[0] + src[1]) if src is not None else 0,
            1 << (4 * dest[0] + dest[1]), size)


def map_move(frame, move):
    mapping = student().get_book().map
    src, dest, size = move
    return mapping(frame, src), mapping(frame, dest), size


@lru_cache(maxsize=4096)
def stabilizers(key):
    fixed = tuple(map(int, key.split(".")[:7]))
    mapping = student().get_book().map
    return [frame for frame in range(8) if tuple(mapping(frame, mask) for mask in fixed) == fixed]


def equivalent_move(key, move):
    return min(map_move(frame, move) for frame in stabilizers(key))


def highlighted_openers(board, reserves, cell, key, frame):
    _, targets, contest = geometry(cell)
    squares = targets | contest
    return sorted({equivalent_move(key, map_move(frame, bits_move((m.src, m.dest, m.size))))
                   for m in helpers.get_valid_moves(board, reserves, 1) if m.dest in squares})


def describe(board, player, move, targets, contest, live):
    src, dest, size = move
    below = next((owner for owner in reversed(board[dest]) if owner), 0)
    tags = []
    if dest in targets:
        tags.append("Three-line square")
    if dest in contest:
        tags.append("Contests all targets")
    if below == 3 - player:
        tags.append("Covers opponent")
    elif below == player:
        tags.append("Covers own piece")
    if size == 2:
        tags.append("Deploys large" if src is None else "Moves large")
    if src is not None and any(src in line for line in live):
        tags.append("Repositions")
    return tags


def line_name(line):
    rows = {r for r, _ in line}
    cols = {c for _, c in line}
    if len(rows) == 1:
        return f"row {min(rows)}"
    if len(cols) == 1:
        return f"column {min(cols)}"
    return "main diagonal" if all(r == c for r, c in line) else "anti-diagonal"


@lru_cache(maxsize=2)
def read_existing(path, stamp):
    with open(path) as file:
        if path.endswith(".json"):
            return json.load(file)
        games = defaultdict(list)
        for line in file:
            try:
                game = json.loads(line)
            except json.JSONDecodeError:
                continue
            games[game["key"]].append(game)
        return games


def existing(name):
    path = os.path.join(book.OUT, name)
    try:
        return read_existing(path, os.stat(path).st_mtime_ns)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def outcome(game, mover):
    if sum(game.get("strikes", {}).values()):
        return 3
    winner = game["winner"]
    return 0 if winner == mover else 1 if winner == 0 else 2


def totals():
    return defaultdict(lambda: [0, 0, 0, 0])


def summarize_counts(counts):
    opponents = {name: tally[:3] for name, tally in counts.items()}
    rates = [w / (w + d + l) for w, d, l in opponents.values() if w + d + l]
    return {"opponents": opponents, "wdl": [sum(x) for x in zip(*opponents.values())] or [0, 0, 0],
            "win_rate": sum(rates) / len(rates) if rates else None,
            "flagged": sum(tally[3] for tally in counts.values()),
            "flagged_by_opponent": {name: tally[3] for name, tally in counts.items() if tally[3]}}


def summarize(games):
    counts = totals()
    for game in games:
        counts[game["opp"]][outcome(game, game["seat"])] += 1
    return summarize_counts(counts)


def played_at(con, arena, key, ply):
    played = defaultdict(lambda: (totals(), totals()))
    rows = con.execute("SELECT * FROM opening_played WHERE key=? AND ply=? AND (?='' OR suite=?)",
                       (key, ply, arena, arena))
    for row in rows:
        move = tuple(json.loads(row["move"]))
        played[move][row["student_moved"]][row["opponent"]][row["outcome"]] += row["games"]
    return played


def suites(con):
    return [{"id": row["id"], "config": json.loads(row["config"])}
            for row in con.execute("SELECT * FROM opening_suites ORDER BY created DESC")]


def results_at(con, suite, key, ply, all_suites=False):
    results = defaultdict(list)
    for row in con.execute("SELECT move,results FROM opening_samples WHERE key=? AND ply=? AND (? OR suite=?)",
                           (key, ply, all_suites, suite)):
        results[tuple(json.loads(row["move"]))].extend(json.loads(row["results"]))
    return results


def self_play(games):
    clean = [g["winner"] for g in games if g["opp"] == "student_agent" and not sum(g["strikes"].values())]
    return [clean.count(1), clean.count(0), clean.count(2)]


def balanced_positions(con, suite, allowed, limit, before=MAX_RESEARCH_PLY):
    groups = {}
    rows = con.execute(
        "SELECT l.spec,l.ply,l.move,s.results FROM opening_lines l JOIN opening_samples s "
        "USING (suite,key,ply,move) WHERE l.suite=? AND l.ply<?", (suite, before))
    for row in rows:
        if row["spec"] not in groups:
            groups[row["spec"]] = json.loads(row["spec"])
            groups[row["spec"]]["wdl"] = [0, 0, 0]
        spec = groups[row["spec"]]
        spec["wdl"] = [a + b for a, b in zip(spec["wdl"], self_play(json.loads(row["results"])))]
    found = {}
    for spec in groups.values():
        start = (spec["obstacle"], spec["removed"])
        wins, draws, losses = spec["wdl"]
        count = wins + draws + losses
        if start not in allowed or not count or len(spec["line"]) >= before:
            continue
        balance = (wins + draws / 2) / count
        if .35 <= balance <= .65:
            line = book.parse_line(spec["line"])
            try:
                _, _, key, _ = position(book.CLASSES[start[0]], start[1], line)
            except ValueError:
                continue
            item = {**spec, "p1_score": balance, "games": count}
            old = found.get((key, len(line)))
            if old is None or old["games"] < count:
                found[key, len(line)] = item
    return sorted(found.values(), key=lambda item: (abs(item["p1_score"] - .5), -item["games"]))[:limit]


@lru_cache(maxsize=9)
def opener_progress_keys(obstacle, removed):
    cell = book.CLASSES[obstacle]
    board, reserves, key, frame = position(cell, removed, [])
    moves = highlighted_openers(board, reserves, cell, key, frame)
    return key, tuple(json.dumps(move) for move in moves)


def sweep_progress(con, job):
    """Read only committed opponent rounds, including completed work from earlier attempts."""
    args = job["args"]
    if args.get("mode") != "openers":
        return None
    target = args["games"]
    opponents = len(args["opponents"])
    suite = next((row["id"] for row in con.execute(
        "SELECT id,config FROM opening_suites WHERE created>=? ORDER BY created DESC", (job["started"],))
        if all(json.loads(row["config"]).get(field) == args[field]
               for field in ("opponents", "nodes", "movetime"))), None)
    saved = defaultdict(dict)
    if suite:
        rows = con.execute("SELECT key,move,COUNT(*) AS rounds FROM opening_samples "
                           "WHERE suite=? AND ply=0 AND sample<? GROUP BY key,move", (suite, target))
        for row in rows:
            saved[row["key"]][row["move"]] = row["rounds"]
    configurations = []
    for obstacle, removed in args["setups"]:
        key, moves = opener_progress_keys(obstacle, removed)
        rounds = [saved[key].get(move, 0) for move in moves]
        configurations.append(dict(obstacle=obstacle, removed=removed, moves=len(moves),
                                   finished_moves=sum(count == target for count in rounds),
                                   games=len(moves) * target * opponents, saved=sum(rounds) * opponents))
    return dict(configurations=configurations, opponents=opponents, per_opponent=target,
                **{field: sum(item[field] for item in configurations)
                   for field in ("moves", "finished_moves", "games", "saved")})


def continuation_tasks(targets):
    tasks = {}
    for cell, removed, line, candidates in targets:
        _, _, key, frame = position(cell, removed, line)
        for candidate in candidates or [None]:
            move = equivalent_move(key, map_move(frame, bits_move(candidate))) if candidate else ()
            tasks.setdefault((key, len(line), move), (cell, removed, line, frame, candidate))
    return tasks


def continuation_progress(con, job):
    args = job["args"]
    if args.get("mode") != "add":
        return None
    plan = args.get("continuation_progress")
    samples = args["games"]
    opponents = len(args["opponents"])
    rows = []
    if plan:
        for task in plan["tasks"]:
            key, ply, move, start = task["sample"]
            done = con.execute(
                "SELECT COUNT(*) FROM opening_samples WHERE suite=? AND key=? AND ply=? AND move=? "
                "AND sample>=? AND sample<?",
                (plan["suite"], key, ply, move, start, start + samples)).fetchone()[0]
            rows.append({**task["position"], "samples": samples, "saved": done})
    else:
        # Jobs started by an older worker only recorded its most recent completed sample.
        match = re.search(r"Continuation (\d+)/\d+ · Sample (\d+)/\d+", job["info"])
        active, saved = map(int, match.groups()) if match else (0, 0)
        targets = args.get("targets") or [(*args["start"], args["pinned"])]
        parsed = [(tuple(cell), removed, book.parse_line(line), book.parse_line(candidates))
                  for cell, removed, line, candidates in targets]
        for i, (cell, removed, line, _, candidate) in enumerate(continuation_tasks(parsed).values(), 1):
            done = samples if job["status"] == "finished" or i < active else saved if i == active else 0
            rows.append(dict(obstacle=book.CLASSES.index(cell), removed=removed, line=line,
                             move=candidate, samples=samples,
                             saved=None if not match and job["status"] in ("stopped", "crashed") else done))
    for row in rows:
        round_size = opponents * (1 if row["move"] else 2)
        row["games"] = row["samples"] * round_size
        row["saved_games"] = None if row["saved"] is None else row["saved"] * round_size
    return rows


@lru_cache(maxsize=128)
def recommendation(cell, removed, line):
    agent = gg.agent_class(student())()
    player = 1 + len(line) % 2
    agent.turns = len(line) // 2

    def remember(board, reserves, ply):
        agent.searcher.saw(agent.board.load(board, reserves), ply % 2)

    board, reserves, _, _ = position(cell, removed, line, before_move=remember)
    if helpers.check_endgame(board, reserves, player, len(line))[0]:
        return None
    state = agent.board.load(board, reserves)
    published = agent.book.lookup(state, player - 1, agent.board.obstacle, agent.board.totals)
    move = agent.step(board, reserves, player, 3 - player)
    raw = (move.src, move.dest, move.size)
    return {"move": raw, "source": "book" if bits_move(raw) == published else "search",
            "depth": agent.searcher.depth_reached}


def search_variation(agent, board, reserves, ply, move, depth):
    """Read a legal continuation from the search table, including immediate wins."""
    engine = student()
    board, reserves = helpers.copy_state(board, reserves)
    search, model = agent.searcher, agent.board
    variation = []
    for offset in range(depth):
        player = 1 + (ply + offset) % 2
        raw = book.game_move(move)
        legal = helpers.Move(*raw)
        if not helpers.check_move_validity(board, reserves, player, legal):
            break
        helpers.execute_move(board, reserves, player, legal)
        variation.append(raw)
        if helpers.check_endgame(board, reserves, 3 - player, ply + offset + 1)[0]:
            break
        state = model.load(board, reserves)
        view = model.view(state)
        reply = 2 - player
        entry = search.table[reply].get(state)
        move = entry[3] if entry and entry[1] == engine.EXACT else None
        if move is None:
            move = search.winning_move(state, reply, model.moves(state, reply, view))
        if move is None:
            break
    return variation


@lru_cache(maxsize=128)
def analysis_lines(cell, removed, line):
    engine = student()
    agent = gg.agent_class(engine)()
    search, model = agent.searcher, agent.board
    ply = len(line)
    side = ply % 2

    def remember(board, reserves, turn):
        search.saw(model.load(board, reserves), turn % 2)

    board, reserves, key, frame = position(cell, removed, line, allow_terminal=True, before_move=remember)
    if helpers.check_endgame(board, reserves, side + 1, ply)[0]:
        return {"lines": [], "choice": None}
    choice = recommendation(cell, removed, line)
    pick = bits_move(choice["move"])
    state = model.load(board, reserves)
    search.saw(state, side)
    search.root = side
    search.extensions = False
    search.start_turn(ply, time.perf_counter() + .8)
    moves = {}
    for m in helpers.get_valid_moves(board, reserves, side + 1):
        move = bits_move((m.src, m.dest, m.size))
        equivalent = equivalent_move(key, map_move(frame, move))
        if move == pick or equivalent not in moves:
            moves[equivalent] = move
    children, terminal = {}, {}
    for move in moves.values():
        child_board, child_reserves = helpers.copy_state(board, reserves)
        helpers.execute_move(child_board, child_reserves, side + 1, helpers.Move(*book.game_move(move)))
        over, winner, _ = helpers.check_endgame(child_board, child_reserves, 2 - side, ply + 1)
        if over:
            terminal[move] = (engine.WIN_SCORE - 1 if winner == side + 1
                              else 1 - engine.WIN_SCORE if winner else 0.0)
        else:
            children[move] = model.play(state, side, move)
    ordered = list(moves.values())
    lines = []
    for depth in range(1, min(6, MAX_PLIES - ply) + 1):
        try:
            scores = terminal.copy()
            for move in ordered:
                if move in children:
                    search.path.clear()
                    scores[move] = -search.search(children[move], 1 - side, depth - 1,
                                                  -engine.INFINITY, engine.INFINITY, 1)
        except engine.OutOfTime:
            break
        ordered.sort(key=lambda move: -scores[move])
        visible = ordered[:8]
        if pick not in visible:
            visible.append(pick)
        lines = [{"score": scores[move], "depth": depth,
                  "moves": search_variation(agent, board, reserves, ply, move, depth),
                  "choice": choice["source"] if move == pick else None} for move in visible]
    return {"lines": lines, "choice": choice}


@lru_cache(maxsize=128)
def quick_analysis(cell, removed, line):
    _, result = analyze((cell, removed, list(line), 2, 0, 0, []))
    return {tuple(item["move"]): item for item in result["moves"]}


def api(con, q):
    import pipeline

    setup(con)
    job = pipeline.status((JOB,))[JOB]
    if q.get("progress") == "1":
        return {"job": job, "sweep": sweep_progress(con, job),
                "continuations": continuation_progress(con, job), "now": time.time()}
    run_list = [{"id": row["id"], "config": json.loads(row["config"])}
                for row in con.execute("SELECT * FROM opening_runs ORDER BY created DESC")]
    pools = suites(con)
    arena = q.get("suite", "")
    suite = arena or (pools[0]["id"] if pools else "")
    if q.get("status") == "1":
        return {"job": job, "runs": run_list, "suites": pools}
    if q.get("balanced") == "1":
        return balanced_positions(con, suite, setup_selection(q.get("setups")), 20,
                                  before=min(MAX_RESEARCH_PLY, int(q.get("before", MAX_RESEARCH_PLY))))
    try:
        obstacle = int(q.get("obstacle", "0"))
        if not 0 <= obstacle < len(book.CLASSES):
            raise ValueError("Invalid obstacle")
        cell = book.CLASSES[obstacle]
        removed = int(q.get("removed", "0"))
        line = book.parse_line(json.loads(q.get("line", "[]")))
        if not 0 <= removed < 3 or len(line) > MAX_PLIES:
            raise ValueError("Invalid opening setup")
        if q.get("analysis") == "1":
            return analysis_lines(cell, removed, tuple(line))
        if q.get("recommendation") == "1":
            return {"recommendation": recommendation(cell, removed, tuple(line))}
        board, reserves, key, frame = position(cell, removed, line, allow_terminal=True)
    except (ValueError, IndexError, TypeError) as exc:
        return {"error": str(exc)}
    ply = len(line)
    run = q.get("run")
    entry = existing("deep.json").get(key, {})
    published = student().get_book().moves.get(tuple(map(int, key.split("."))))
    current = results_at(con, suite, key, ply, all_suites=not arena)
    if not arena:
        if entry.get("ply") == ply:
            for game in existing("trial.jsonl").get(key, []):
                current[equivalent_move(key, tuple(game["cand"]))].append(game)
        for row in con.execute("SELECT move,result FROM opening_games WHERE key=? AND ply=?", (key, ply)):
            move = equivalent_move(key, tuple(json.loads(row["move"])))
            current[move].append(json.loads(row["result"]))
    played = played_at(con, arena, key, ply)
    if run:
        record = con.execute("SELECT data FROM opening_positions WHERE run=? AND key=? AND ply=?",
                             (run, key, ply)).fetchone()
    else:
        record = con.execute("SELECT p.data FROM opening_positions p JOIN opening_runs r ON r.id=p.run "
                             "WHERE p.key=? AND p.ply=? ORDER BY r.created DESC LIMIT 1", (key, ply)).fetchone()
    ranked = json.loads(record[0]) if record else {}
    inverse = student().INVERSE[frame]
    screened = {tuple(item["move"]): item for item in ranked.get("moves", [])}
    old_scores = {}
    for score, move in entry.get("top", []):
        old_scores.setdefault(equivalent_move(key, tuple(move)), score)
    live, targets, contest = geometry(cell)
    moves = []
    over, winner, _ = helpers.check_endgame(board, reserves, 1 + ply % 2, ply)
    fallback = {} if over else quick_analysis(cell, removed, tuple(line))
    for m in [] if over else helpers.get_valid_moves(board, reserves, 1 + ply % 2):
        raw = (m.src, m.dest, m.size)
        canonical = map_move(frame, bits_move(raw))
        equivalent = equivalent_move(key, canonical)
        item = screened.get(equivalent) or fallback.get(equivalent, {})
        score, depth = item.get("score"), item.get("depth")
        if equivalent not in screened and equivalent in old_scores:
            score, depth = old_scores[equivalent], max(1, entry["depth"] - 1)
        shift = next(t for t in stabilizers(key) if map_move(t, canonical) == equivalent)
        mapping = student().get_book().map
        routes = {mapping(inverse, mapping(student().INVERSE[shift], mask)) for mask in item.get("routes", [])}
        pinned_pieces = [book.cell_of(mapping(inverse, mapping(student().INVERSE[shift], mask)))
                         for mask in item.get("pinned_pieces", [])]
        moves.append(dict(move=raw, planned=canonical == published,
                          tested=summarize(current[equivalent]),
                          played=[summarize_counts(counts) for counts in played[equivalent]],
                          equivalent=equivalent, score=score, depth=depth,
                          pressure=item.get("pressure"), attack=item.get("attack"),
                          routes=[line_name(row) for row in live
                                  if sum(1 << (4 * r + c) for r, c in row) in routes],
                          pinned_pieces=pinned_pieces,
                          tags=describe(board, 1 + ply % 2, raw, targets, contest, live)))
    ordered = ranked.get("moves", [])
    line_trials = current[()]
    return dict(job=job, runs=run_list, run=run, suites=pools, suite=suite, max_ply=MAX_PLIES, win_bound=student().WIN_BOUND,
                roster=OPPONENTS, default_pool=DEFAULT_POOL, finished=over, winner=winner,
                line_stats=[summarize([g for g in line_trials if g["seat"] == seat]) for seat in (1, 2)],
                self_play=self_play(line_trials), key=key, board=board.tolist(), reserves=reserves[1:].tolist(),
                targets=sorted(targets), contest=sorted(contest), moves=moves, ply=ply,
                best=book.game_move(map_move(inverse, tuple(ordered[0]["move"]))) if ordered else None)


def setup_selection(value):
    if value is None:
        return {(i, size) for i in range(3) for size in range(3)}
    selected = set()
    for item in json.loads(value):
        i, size = item
        if i not in range(3) or size not in range(3):
            raise ValueError("Invalid starting configuration")
        selected.add((i, size))
    if not selected:
        raise ValueError("Select at least one starting configuration")
    return selected


def export_book(con, q):
    setup(con)
    pools = suites(con)
    suite = q.get("suite") or (pools[0]["id"] if pools else "")
    allowed = setup_selection(q.get("setups"))
    minimum, count = int(q.get("min_games", 1)), int(q.get("top", 3))
    variant = int(q.get("variant", 1))
    if minimum < 1 or count not in range(1, 11) or variant not in range(1, 11):
        raise ValueError("Choose a positive sample minimum and one to ten alternatives")
    roster = next((p["config"]["opponents"] for p in pools if p["id"] == suite), [])
    entries, alternatives = student().get_book().moves.copy(), {}
    groups = defaultdict(lambda: defaultdict(list))
    rows = con.execute(
        "SELECT l.key,l.ply,l.move,l.spec,s.results FROM opening_lines l JOIN opening_samples s "
        "USING (suite,key,ply,move) WHERE l.suite=? AND l.move!='[]'", (suite,))
    for row in rows:
        spec = json.loads(row["spec"])
        if (spec["obstacle"], spec["removed"]) in allowed:
            groups[row["key"], row["ply"]][row["move"]].extend(json.loads(row["results"]))
    selected = set()
    for (key, ply), moves in sorted(groups.items(), key=lambda item: item[0][1]):
        if key in selected:
            continue
        ranked = []
        for move, results in moves.items():
            stats = summarize(results)
            if stats["win_rate"] is not None and all(sum(stats["opponents"].get(o, [])) >= minimum for o in roster):
                ranked.append({"move": json.loads(move), **stats})
        ranked.sort(key=lambda item: (item["win_rate"], -item["wdl"][2] / sum(item["wdl"]), sum(item["wdl"])),
                    reverse=True)
        if ranked:
            selected.add(key)
            entries[tuple(map(int, key.split(".")))] = ranked[variant - 1 if variant <= len(ranked) else 0]["move"]
            alternatives[key] = {"ply": ply, "moves": ranked[:count]}
    if q.get("format") == "json":
        return "opening-candidates.json", json.dumps({"suite": suite, "positions": alternatives}, indent=2).encode()
    codec = student().Book.entry
    encoded = " ".join(codec(key, move) for key, move in sorted(entries.items())).encode()
    other_bytes = Path(gg.STUDENT).stat().st_size - len(student().BOOK.encode())
    if len(encoded) + other_bytes > 5_000_000:
        raise ValueError("Book would exceed 5 MB in the submission. Narrow the setup selection or raise the game minimum.")
    return "book.txt", encoded


def analyze(task):
    cell, removed, line, depth, count, margin, pinned = task
    agent = gg.agent_class(student())()
    board, reserves, key, frame = position(cell, removed, line)
    state = agent.board.load(board, reserves)
    p = len(line) % 2
    search = agent.searcher
    search.root = p
    search.start_turn(len(line), time.perf_counter() + 3600)
    search.ext_limit = 0
    search.repetition = False
    engine = student()
    view = agent.board.view(state)
    playable = agent.board.moves(state, p, view)
    shallow_scores = {}
    for move in playable:
        child = agent.board.play(state, p, move)
        top = agent.board.view(child)[p][1]
        won = agent.board.lines.full[top] & agent.board.live
        shallow_scores[move] = engine.WIN_SCORE - 1 if won else -search.search(
            child, 1 - p, 1, -engine.INFINITY, engine.INFINITY, 1)
    legal = {bits_move((m.src, m.dest, m.size)) for m in helpers.get_valid_moves(board, reserves, p + 1)}
    live, targets, contest = geometry(cell)
    line_masks = [sum(1 << (4 * r + c) for r, c in row) for row in live]
    published = agent.book.lookup(state, p, agent.board.obstacle, agent.board.totals)
    for move in legal - shallow_scores.keys():
        shallow_scores[move] = 1 - engine.WIN_SCORE
    ranked = sorted(shallow_scores.items(), key=lambda item: (-item[1], item[0]))
    candidates = {move for move, _ in ranked[:8]}
    geometry_moves = {bits_move((None, square, size)) for square in targets | contest for size in range(3)}
    if not line:
        candidates.update(geometry_moves)
    if published in legal:
        candidates.add(published)
    pinned = list(dict.fromkeys(equivalent_move(key, map_move(frame, bits_move(move))) for move in pinned))
    candidates = {equivalent_move(key, map_move(frame, move)) for move in candidates}
    candidates.update(pinned)
    rows = []
    seen = set()
    inverse = student().INVERSE[frame]
    for move, _ in ranked:
        canonical = equivalent_move(key, map_move(frame, move))
        if canonical in seen:
            continue
        seen.add(canonical)
        move = map_move(inverse, canonical)
        shallow = shallow_scores[move]
        child = agent.board.play(state, p, move)
        view = agent.board.view(child)
        pressure = len(set(agent.board.threats(child, p, view)))
        own, enemy_large = view[p][1], view[1 - p][0][2]
        routes = [agent.book.map(frame, mask) for mask in line_masks
                  if not (mask & enemy_large) and (mask & own).bit_count() >= 2]
        pinned_pieces = sorted({agent.book.map(frame, square)
                                for square, _ in agent.board.pins(view[1 - p][2], own)})
        score, actual_depth = shallow, 2
        if depth > 2 and canonical in candidates:
            if abs(shallow) < engine.WIN_BOUND:
                search.forget()
                score = -search.search(child, 1 - p, depth - 1, -engine.INFINITY, engine.INFINITY, 1)
            actual_depth = depth
        raw = book.game_move(map_move(inverse, canonical))
        plan = describe(board, p + 1, raw, targets, contest, live)
        rows.append(dict(move=canonical, score=score, depth=actual_depth, pressure=pressure,
                         attack=len(routes), routes=routes, pinned_pieces=pinned_pieces, plan=plan))
    rows.sort(key=lambda row: (row["depth"], row["score"]), reverse=True)
    if not rows:
        return key, {"moves": [], "trials": []}
    best = rows[0]
    eligible = [row for row in rows if row["depth"] == best["depth"] and row["score"] >= best["score"] - margin]
    trials = eligible[:count]
    if len(trials) >= 3:
        distinctive = max(eligible[1:], key=lambda row: (row["pressure"], row["attack"],
                                                          row["plan"] != best["plan"], row["score"]))
        if distinctive not in trials:
            trials[-1] = distinctive
    chosen = pinned or [row["move"] for row in trials]
    return key, {"moves": rows, "trials": chosen}


class TrialEngine(gg.Engine):
    def __init__(self, path, nodes, movetime, seed):
        super().__init__(path, nodes=nodes or None, movetime=movetime or None)
        self.seed = seed

    def new_agent(self):
        agent = super().new_agent()
        if hasattr(agent, "use_book"):
            agent.use_book = False
        if isinstance(getattr(agent, "rng", None), np.random.Generator):
            agent.rng = np.random.default_rng(self.seed)
        if isinstance(getattr(agent, "rng", None), random.Random):
            agent.rng.seed(self.seed)
        return agent


def trial(task):
    cell, removed, line, opponent, nodes, movetime, sample, seat = task
    frame = sample % 8
    seed = 2 * sample + seat
    opening = [book.game_move(map_move(frame, bits_move(item))) for item in line]
    cell = student().Book.symmetry(frame, *cell)
    trials = [TrialEngine(gg.STUDENT, nodes, movetime, seed),
              TrialEngine(os.path.join(gg.ROOT, "agents", opponent + ".py"), nodes, movetime, seed)]
    if seat == 2:
        trials.reverse()
    steps = []
    layout = student().Board()

    def record_move(board, reserves, ply, move):
        key, orientation = canonical_position(layout, board, reserves, ply)
        raw = bits_move((move.src, move.dest, move.size))
        steps.append((key, ply, equivalent_move(key, map_move(orientation, raw))))

    game = gg.play_game(*trials, cell, removed, opening, random.Random(seed),
                        opening_history=True, on_move=record_move)
    return dict(winner=game["winner"], seat=seat, opp=opponent, strikes=game["strikes"],
                plies=game["plies"], reason=game["reason"], steps=steps)


def batch(items, size):
    iterator = iter(items)
    while group := list(islice(iterator, size)):
        yield group


def prepare_samples(con, suite, cell, removed, line, key, frame, move):
    ply = len(line)
    encoded = json.dumps(move)
    forced = line + [book.game_move(map_move(student().INVERSE[frame], move))] if move else line
    spec = {"obstacle": book.CLASSES.index(cell), "removed": removed, "line": forced}
    con.execute("INSERT OR IGNORE INTO opening_lines VALUES (?,?,?,?,?)",
                (suite, key, ply, encoded, json.dumps(spec)))
    spec = json.loads(con.execute("SELECT spec FROM opening_lines WHERE suite=? AND key=? AND ply=? AND move=?",
                                  (suite, key, ply, encoded)).fetchone()[0])
    # Keep the same reference line and orientation when adding samples from a transposition.
    cell = book.CLASSES[spec["obstacle"]]
    forced = book.parse_line(spec["line"])
    played = {row[0] for row in con.execute("SELECT sample FROM opening_samples WHERE suite=? AND key=? AND ply=? "
                                           "AND move=?", (suite, key, ply, encoded))}
    return cell, forced, encoded, played


def save_sample(con, suite, key, ply, encoded, sample, games):
    counts = Counter()
    summaries = []
    for game in games:
        summaries.append({name: value for name, value in game.items() if name != "steps"})
        for visited, turn, raw in game.get("steps", ()):
            mover = 1 + turn % 2
            counts[visited, turn, json.dumps(raw), game["opp"], mover == game["seat"], outcome(game, mover)] += 1
    with con:
        cursor = con.execute("INSERT OR IGNORE INTO opening_samples VALUES (?,?,?,?,?,?)",
                             (suite, key, ply, encoded, sample, json.dumps(summaries)))
        if cursor.rowcount:
            con.executemany(
                "INSERT INTO opening_played VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT DO UPDATE SET games=games+excluded.games",
                ((suite, *entry, count) for entry, count in counts.items()))


def sample_position(con, pool, args, suite, cell, removed, line, key, frame, move, stopped, progress=""):
    ply = len(line)
    cell, forced, encoded, played = prepare_samples(con, suite, cell, removed, line, key, frame, move)
    con.commit()
    start = max(played, default=-1) + 1 if args.mode == "add" else 0
    target = start + args.games
    seats = (1 + ply % 2,) if move else (1, 2)
    for sample in range(start, target):
        if stopped():
            return
        if sample in played:
            continue
        # A replicate is recorded atomically for every opponent and requested seat.
        jobs = [(cell, removed, forced, opponent, args.nodes, args.movetime, sample, seat)
                for opponent in args.opponents for seat in seats]
        games = list(pool.map(trial, jobs))
        save_sample(con, suite, key, ply, encoded, sample, games)
        if args.mode == "add":
            db.job_heartbeat(con, JOB, f"{progress}Sample {sample - start + 1}/{args.games} · {len(jobs)} games per sample")


def sweep_openers(con, pool, args, suite, starts, stopped):
    """Fill the same number of complete opponent rounds for every highlighted first move."""
    entries = []
    for cell, removed, line in starts:
        board, reserves, key, frame = position(cell, removed, line)
        for move in highlighted_openers(board, reserves, cell, key, frame):
            ref_cell, forced, encoded, played = prepare_samples(con, suite, cell, removed, line, key, frame, move)
            entries.append((ref_cell, removed, forced, key, encoded, played))
    con.commit()
    rounds = ((key, encoded, sample, cell, removed, forced)
              for sample in range(args.games) for cell, removed, forced, key, encoded, played in entries
              if sample not in played)
    opponents = args.opponents
    total = len(entries) * args.games * len(opponents)
    completed = sum(sum(sample < args.games for sample in item[-1]) for item in entries) * len(opponents)
    pending = {}
    results = {}
    exhausted = False
    db.job_heartbeat(con, JOB, f"{len(entries)} first moves · {completed:,}/{total:,} games saved")
    while pending or (not exhausted and not stopped()):
        while len(pending) < 2 * args.workers and not exhausted and not stopped():
            item = next(rounds, None)
            if item is None:
                exhausted = True
                break
            key, encoded, sample, cell, removed, forced = item
            identity = (key, encoded, sample)
            results[identity] = []
            for opponent in opponents:
                task = (cell, removed, forced, opponent, args.nodes, args.movetime, sample, 1)
                pending[pool.submit(trial, task)] = identity
        if stopped():
            for future in pending:
                future.cancel()
            break
        if not pending:
            break
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            key, encoded, sample = identity = pending.pop(future)
            games = results[identity]
            games.append(future.result())
            if len(games) == len(opponents):
                save_sample(con, suite, key, 0, encoded, sample, games)
                del results[identity]
                completed += len(opponents)
                db.job_heartbeat(con, JOB, f"{len(entries)} first moves · {completed:,}/{total:,} games saved")
    return f"{len(entries)} first moves · {completed:,}/{total:,} games saved"


def ranking(data, games):
    rates = {move: summarize(results)["win_rate"] for move, results in games.items()}

    def win_rate(row):
        rate = rates.get(tuple(row["move"]))
        return rate if rate is not None else -1
    return sorted(data["moves"], key=win_rate, reverse=True)


def research(con, args, stopped):
    config = dict(vars(args))
    config.pop("workers")
    if not config["targets"]:
        config.pop("targets")
    digest = hashlib.sha256(Path(gg.STUDENT).read_bytes())
    for opponent in config["opponents"]:
        digest.update(Path(gg.ROOT, "agents", opponent + ".py").read_bytes())
    cohort = {"engine": digest.hexdigest()[:12], "opponents": args.opponents, "nodes": args.nodes,
              "movetime": args.movetime}
    suite = hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest()[:12]
    if not con.execute("SELECT 1 FROM opening_suites WHERE id=?", (suite,)).fetchone():
        # Older CLI runs stored the omitted clock as integer zero.
        suite = next((item["id"] for item in suites(con) if item["config"] == cohort), suite)
    config["suite"] = suite
    config["engine"] = cohort["engine"]
    config["research"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    con.execute("INSERT INTO opening_suites VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET created=excluded.created",
                (suite, json.dumps(cohort), time.time()))
    run = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    con.execute("INSERT OR IGNORE INTO opening_runs VALUES (?,?,?)", (run, json.dumps(config), time.time()))
    con.commit()
    if args.mode == "balanced":
        close = balanced_positions(con, args.suite or suite, set(map(tuple, args.setups)),
                                   args.balanced_limit, before=args.plies)
        starts = [(book.CLASSES[s["obstacle"]], s["removed"], book.parse_line(s["line"])) for s in close]
    elif args.start:
        starts = [args.start]
    elif args.mode == "add":
        starts = [target[:3] for target in args.targets]
    else:
        starts = [(book.CLASSES[i], size, []) for i, size in args.setups]
    if not starts:
        print("There are no balanced positions within the selected setups and move limit.", flush=True)
        return None
    layers = defaultdict(lambda: defaultdict(dict))
    for cell, removed, line in starts:
        _, _, key, _ = position(cell, removed, line)
        layers[len(line)][cell, removed][key] = (cell, removed, line)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "openers":
            return sweep_openers(con, pool, args, suite, starts, stopped)
        if args.mode == "add":
            tasks = continuation_tasks(args.targets or [(*args.start, args.pinned)])
            plan = []
            for (key, ply, move), (cell, removed, line, _, candidate) in tasks.items():
                encoded = json.dumps(move)
                first = con.execute("SELECT COALESCE(MAX(sample)+1,0) FROM opening_samples "
                                    "WHERE suite=? AND key=? AND ply=? AND move=?",
                                    (suite, key, ply, encoded)).fetchone()[0]
                plan.append({"sample": (key, ply, encoded, first),
                             "position": dict(obstacle=book.CLASSES.index(cell), removed=removed,
                                              line=line, move=candidate)})
            con.execute("UPDATE jobs SET args=json_set(args,'$.continuation_progress',json(?)) WHERE name=?",
                        (json.dumps(dict(suite=suite, tasks=plan)), JOB))
            con.commit()
            for index, ((key, _, move), (cell, removed, line, frame, _)) in enumerate(tasks.items(), 1):
                if stopped():
                    break
                sample_position(con, pool, args, suite, cell, removed, line, key, frame, move, stopped,
                                progress=f"Continuation {index}/{len(tasks)} · ")
            return run
        for ply in range(min(layers), args.plies):
            frontier = layers.pop(ply, {})
            positions = (item for setup_positions in frontier.values() for item in setup_positions.items())
            total = sum(map(len, frontier.values()))
            completed = 0
            next_layer = layers[ply + 1]
            for group in batch(positions, args.workers):
                if stopped():
                    return run
                cached = {}
                for key, _ in group:
                    row = con.execute("SELECT data FROM opening_positions WHERE run=? AND key=? AND ply=?",
                                      (run, key, ply)).fetchone()
                    if row:
                        cached[key] = json.loads(row[0])
                pinned = args.pinned if args.start and ply == len(args.start[2]) else []
                pending = [(*spec, args.depth, args.candidates, args.margin, pinned)
                           for key, spec in group if key not in cached]
                for key, data in pool.map(analyze, pending):
                    cached[key] = data
                    con.execute("INSERT OR IGNORE INTO opening_positions VALUES (?,?,?,?)",
                                (run, key, ply, json.dumps(data)))
                con.commit()
                db.job_heartbeat(con, JOB, f"Move {ply + 1} · {completed}/{total} positions completed · running trials")
                for key, (cell, removed, line) in group:
                    if stopped():
                        return run
                    board, reserves, _, frame = position(cell, removed, line)
                    inv = student().INVERSE[frame]
                    data = cached[key]
                    for move in data["trials"] if args.candidates or pinned else []:
                        sample_position(con, pool, args, suite, cell, removed, line, key, frame, tuple(move), stopped)
                    upcoming = next_layer[cell, removed]
                    if ply + 1 == args.plies or (args.positions and len(upcoming) >= args.positions):
                        continue
                    _, targets, contest = geometry(cell)
                    games = results_at(con, suite, key, ply)
                    moves = [book.game_move(map_move(inv, row["move"])) for row in ranking(data, games)]
                    legal = [(m.src, m.dest, m.size) for m in helpers.get_valid_moves(board, reserves, ply % 2 + 1)]
                    if ply == 0 and args.scope == "geometry":
                        shortlist = targets | contest
                        expand = [m for m in moves if m[1] in shortlist]
                    elif ply == 0 or not args.width:
                        expand = moves + [m for m in legal if m not in moves]
                    else:
                        expand = moves[:args.width]
                    for move in expand:
                        child = line + [move]
                        try:
                            _, _, child_key, _ = position(cell, removed, child)
                        except ValueError:  # A decided game has no next opening decision.
                            continue
                        upcoming.setdefault(child_key, (cell, removed, child))
                        if args.positions and len(upcoming) >= args.positions:
                            break
                completed += len(group)
                db.job_heartbeat(con, JOB, f"Move {ply + 1} · {completed}/{total} positions completed · run {run}")
    return run


def parse_target(selected, max_ply):
    obstacle, removed = selected["obstacle"], selected["removed"]
    line = book.parse_line(selected["line"])
    if not 0 <= obstacle < len(book.CLASSES) or not 0 <= removed < 3 or len(line) > max_ply:
        raise ValueError("Invalid opening setup")
    cell = book.CLASSES[obstacle]
    board, reserves, _, _ = position(cell, removed, line)
    ply = len(line)
    if helpers.check_endgame(board, reserves, 1 + ply % 2, ply)[0]:
        raise ValueError("Choose a position where the game is still in progress")
    candidates = book.parse_line(selected.get("moves", []))
    if any(not helpers.check_move_validity(board, reserves, 1 + ply % 2, helpers.Move(*move))
           for move in candidates):
        raise ValueError("Choose legal moves at the selected position")
    return cell, removed, line, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--plies", type=int, choices=range(1, MAX_RESEARCH_PLY + 1), default=5, help="last move to research")
    parser.add_argument("--positions", type=int, default=4, help="positions per setup per ply, zero for all")
    parser.add_argument("--width", type=int, default=4, help="replies to expand below the root, zero for all legal moves")
    parser.add_argument("--depth", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--candidates", type=int, default=3, help="moves per trial, zero disables games")
    parser.add_argument("--nodes", type=int, default=20000)
    parser.add_argument("--movetime", type=float, default=0.0, help="seconds per continuation move, overrides nodes")
    parser.add_argument("--margin", type=float, default=3)
    parser.add_argument("--opponents", default=",".join(DEFAULT_POOL))
    parser.add_argument("--frames", type=int, choices=range(1, 9), help=argparse.SUPPRESS)
    parser.add_argument("--games", type=int, help="games per opponent and candidate, or per seat for a fixed line")
    parser.add_argument("--mode", choices=("openers", "tree", "add", "balanced"), default="openers")
    parser.add_argument("--suite", help="result group used to find balanced positions")
    parser.add_argument("--balanced-limit", type=int, default=5)
    parser.add_argument("--setups", help="JSON list of obstacle-class and removed-size pairs")
    parser.add_argument("--removed", type=int, choices=(-1, 0, 1, 2), default=-1)
    parser.add_argument("--scope", choices=("geometry", "all"), default="geometry")
    parser.add_argument("--start", help="JSON object with the obstacle class, removed size and opening line")
    parser.add_argument("--targets", help="JSON list of positions and optional forced moves for add mode")
    args = parser.parse_args()
    requested = {name.strip() for name in args.opponents.split(",") if name.strip()}
    args.opponents = [name for name in OPPONENTS if name in requested]
    if not requested or not requested <= set(OPPONENTS):
        parser.error("Choose opponents from " + ", ".join(OPPONENTS))
    if args.games is None:
        args.games = args.frames or (DEFAULT_OPENER_GAMES if args.mode == "openers" else 1)
    if args.workers is None:
        args.workers = min(30 if args.mode == "openers" else 4, os.cpu_count() or 1)
    if args.mode == "openers" and args.setups is None and args.removed == -1:
        args.removed = 0
    try:
        args.setups = sorted(pair for pair in setup_selection(args.setups) if args.removed in (-1, pair[1]))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    if not args.setups or args.games < 1 or args.balanced_limit < 1:
        parser.error("Choose a setup and positive game and position counts")
    if args.mode == "openers" and args.start:
        parser.error("The first-move sweep starts from the selected empty boards")
    if args.targets and (args.mode != "add" or args.start):
        parser.error("Use a list of positions only for add mode, without --start")
    if args.mode == "add" and not (args.start or args.targets):
        parser.error("Choose an opening to continue")
    if not 1 <= args.workers <= max(1, os.cpu_count() or 1) or min(args.positions, args.width, args.candidates) < 0:
        parser.error("Invalid workers, position limit, width or candidate count")
    if not 0 <= args.movetime <= 2 or args.nodes <= 0 or not 0 <= args.margin < float("inf"):
        parser.error("Use a positive node budget, a clock between 0 and 2, and a finite nonnegative margin")
    if args.movetime:
        args.nodes = 0
    args.pinned = []
    try:
        if args.targets:
            batch_targets = json.loads(args.targets)
            if not isinstance(batch_targets, list) or not batch_targets:
                raise ValueError("Choose at least one position")
            args.targets = [parse_target(target, MAX_PLIES - 1) for target in batch_targets]
        if args.start:
            max_ply = MAX_PLIES - 1 if args.mode == "add" else args.plies - 1
            cell, removed, line, args.pinned = parse_target(json.loads(args.start), max_ply)
            args.start = (cell, removed, line)
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        parser.error(str(exc))
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    os.makedirs(db.RESULTS, exist_ok=True)
    with open(os.path.join(db.RESULTS, "opening-research.lock"), "a") as lock, db.connect() as con:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Opening research is already running.", flush=True)
            return
        setup(con)
        db.job_started(con, JOB, vars(args))
        try:
            run = research(con, args, lambda: stopping)
        except Exception:
            db.job_heartbeat(con, JOB, "Research failed. See the job log.", "crashed")
            raise
        info = run if args.mode == "openers" else (f"Run {run}" if run else "No balanced positions before the selected last move")
        db.job_heartbeat(con, JOB, info, "stopped" if stopping else "finished")


if __name__ == "__main__":
    main()
