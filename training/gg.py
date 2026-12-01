"""Shared pieces of the training ground. Not submitted.

Everything here runs outside the tournament rules (several processes, files), which is fine:
only agents/student_agent.py is submitted and it never imports this.

  load_version   load a copy of student_agent.py (or any agent file) under its own name
  Engine         one agent version + its weights + a budget (nodes or seconds per move)
  setups         the 48 starts (16 obstacle cells x 3 removed sizes), with their symmetry class
  play_game      play one game the way the tournament does (strikes, forfeits, ply cap)
  play_pair      the same start and opening twice, seats swapped

Why a node budget: at a fixed number of nodes the result does not depend on how busy the machine
is, so 30 games can run in parallel and still be fair. Why random openings: the agent is
deterministic, so without them two versions can only ever play 48 different games (9 up to symmetry).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one numpy thread per process, as in the tournament
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import importlib.util
import math
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import helpers
import store
from constants import *

STUDENT = os.path.join(ROOT, "agents", "student_agent.py")

_LOADED = {}


def load_version(path):
    """Return the module of the agent file at `path`, loaded once per process.

    Importing the `agents` package already registers the built-in agents, and every version
    registers itself as "student_agent", so the file is run with a register_agent that does not
    complain about a name it has seen. This is a training script; the submitted agent never
    touches the registry."""
    path = os.path.abspath(path)
    if path not in _LOADED:
        import agents  # noqa: F401  (registers the built-in agents once)
        real = store.register_agent
        store.register_agent = lambda name="": (lambda cls: cls)
        try:
            name = f"gg_version_{len(_LOADED)}"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        finally:
            store.register_agent = real
        _LOADED[path] = module
    return _LOADED[path]


def agent_class(module):
    """Return the agent class of a loaded file: StudentAgent, or the one Agent subclass defined
    there (for the baselines, e.g. agents/greedy_agent.py)."""
    if hasattr(module, "StudentAgent"):
        return module.StudentAgent
    from agents.agent import Agent
    found = [v for v in vars(module).values()
             if isinstance(v, type) and issubclass(v, Agent) and v is not Agent and v.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError(f"{module.__file__}: expected one Agent subclass, found {len(found)}")
    return found[0]


# ------------------------------------------------------------------------------- setups

def setup_class(cell):
    """Return 'corner', 'edge' or 'centre' for an obstacle cell (r, c). The 8 symmetries of the
    square map every cell to one of (0, 0), (0, 1) and (1, 1)."""
    r, c = cell
    r, c = min(r, BOARD_SIZE - 1 - r), min(c, BOARD_SIZE - 1 - c)
    if (r, c) == (0, 0):
        return "corner"
    if (r, c) == (1, 1):
        return "centre"
    return "edge"


SIZE_LETTER = "SML"
SETUPS = [((cell // BOARD_SIZE, cell % BOARD_SIZE), removed)
          for cell in range(BOARD_SIZE * BOARD_SIZE) for removed in range(NUM_SIZES)]


def make_start(cell, removed):
    """Return (board, reserves) for a start with this obstacle cell and removed size."""
    board = np.zeros((BOARD_SIZE, BOARD_SIZE, NUM_SIZES), dtype=np.int8)
    board[cell[0], cell[1], :] = OBSTACLE
    reserves = np.zeros((3, NUM_SIZES), dtype=np.int8)
    for p in (PLAYER_1, PLAYER_2):
        reserves[p, :] = INITIAL_RESERVE
        reserves[p, removed] -= 1
    return board, reserves


def random_opening(cell, removed, plies, rng):
    """Return a list of `plies` random legal moves from this start that does not end the game.
    Moves are kept as (src, dest, size) tuples so they can be sent between processes."""
    while True:
        board, reserves = make_start(cell, removed)
        moves, ok = [], True
        for ply in range(plies):
            p = 1 + ply % 2
            legal = helpers.get_valid_moves(board, reserves, p)
            move = legal[rng.randrange(len(legal))]
            helpers.execute_move(board, reserves, p, move)
            moves.append((move.src, move.dest, move.size))
            if helpers.check_endgame(board, reserves, 3 - p, ply + 1)[0]:
                ok = False
                break
        if ok:
            return moves


# ------------------------------------------------------------------------------- engines

class Engine:
    """How one side plays: an agent file, its model (weights, style, pattern table) and a budget.

    nodes:    stop each move's search after this many nodes (machine independent, reproducible)
    movetime: or stop after this many seconds (the real thing; run few games in parallel)
    Neither:  the agent's own clock, exactly as in the tournament.

    Hooks it relies on in the agent (keep these names when you change student_agent.py):
      agent.evaluator.weights   the dict the evaluation reads
      agent.evaluator.set_patterns(table), agent.evaluator.set_net(params),
      agent.set_style(dict)   (core_agent.py only)
      agent.searcher.search     the recursive search, wrapped to count nodes
      agent.searcher.nodes      the node counter of the current move
      agent.margin              seconds of the 2 s limit the agent leaves unused
      module.OutOfTime          the exception the search stops on
      agent.turns               how many moves the agent has made (set after a random opening)
    """

    def __init__(self, path=STUDENT, weights=None, nodes=None, movetime=None, label=None,
                 style=None, patterns=None, net=None):
        self.path, self.weights, self.nodes, self.movetime = path, dict(weights or {}), nodes, movetime
        self.style, self.patterns, self.net = dict(style or {}), patterns, net
        self.label = label or os.path.basename(path)

    def spec(self):
        """Return a picklable description, to send to worker processes."""
        return (self.path, self.weights, self.nodes, self.movetime, self.label, self.style, self.patterns, self.net)

    @classmethod
    def from_spec(cls, spec):
        return cls(*spec)

    def new_agent(self):
        """Return a fresh agent for one game, set up with this engine's model and budget."""
        module = load_version(self.path)
        agent = agent_class(module)()
        if self.weights and hasattr(agent, "evaluator"):
            agent.evaluator.weights = {**agent.evaluator.weights, **self.weights}
        if self.patterns and hasattr(agent.evaluator, "set_patterns"):
            agent.evaluator.set_patterns(load_table(self.patterns))
        if self.net and hasattr(agent.evaluator, "set_net"):
            agent.evaluator.set_net(load_net(self.net))
        if self.style and hasattr(agent, "set_style"):
            agent.set_style(self.style)
        if self.nodes is not None and hasattr(agent, "searcher"):
            agent.margin = -1e9                                  # never stop on time
            searcher, budget, out = agent.searcher, self.nodes, module.OutOfTime
            inner = searcher.search

            def search(*args):
                if searcher.nodes >= budget:
                    raise out
                return inner(*args)

            searcher.search = search                             # recursive calls go through here too
        elif self.movetime is not None:
            agent.margin = STEP_TIME_LIMIT - self.movetime
        return agent


_TABLES = {}


def load_table(path):
    """Return the pattern table saved at `path` (a .npy file), read once per process."""
    if path not in _TABLES:
        _TABLES[path] = np.load(path)
    return _TABLES[path]


_NETS = {}


def load_net(path):
    """Return the network saved at `path` (a .npz with W1, b1, w2, b2), read once per process."""
    if path not in _NETS:
        data = np.load(path)
        _NETS[path] = (data["W1"], data["b1"], data["w2"], float(data["b2"]))
    return _NETS[path]


# ------------------------------------------------------------------------------- games

def play_game(engine_1, engine_2, cell, removed, opening=(), rng=None, record=None, opening_history=False, on_move=None):
    """Play one game, engine_1 as player 1. Returns a dict with winner (0 draw, 1, 2), reason,
    plies, strikes per player, and the slowest move of each player in seconds.

    record: optional function (board, reserves, player) -> sample or None, called before every
    move; the samples come back in "samples" as (player, sample, score) for the gradient training.
    score is what the mover's own search thought of the position (from the mover's side), or None
    when the mover has no search (greedy, random) or found the move without searching.
    on_move: optional callback for each accepted continuation move before it is applied,
    receiving (board, reserves, ply, move). The supplied opening is already on the board."""
    rng = rng or random.Random(0)
    board, reserves = make_start(cell, removed)
    agents = {1: engine_1.new_agent(), 2: engine_2.new_agent()}
    engines = {1: engine_1, 2: engine_2}
    strikes, slowest = {1: 0, 2: 0}, {1: 0.0, 2: 0.0}
    ply = 0
    opening_boards = []
    for src, dest, size in opening:                              # both agents just watch the opening
        if opening_history:
            opening_boards.append((board.copy(), reserves.copy()))
        helpers.execute_move(board, reserves, 1 + ply % 2, helpers.Move(src, dest, size))
        ply += 1
    for p in (1, 2):                                             # the agent counts its own turns
        if hasattr(agents[p], "turns"):
            agents[p].turns = (ply + 2 - p) // 2
        if opening_boards and hasattr(agents[p], "searcher") and hasattr(agents[p].searcher, "saw"):
            for i, (previous, hand) in enumerate(opening_boards):
                state = agents[p].board.load(previous, hand)
                agents[p].searcher.saw(state, i % 2)
    if opening_history and opening:
        over, winner, reason = helpers.check_endgame(board, reserves, 1 + ply % 2, ply)
        if over:
            return dict(winner=winner, reason=reason, plies=ply, strikes=strikes, slowest=slowest, samples=[])
    samples = []
    while True:
        p = 1 + ply % 2
        sample = record(board, reserves, p) if record is not None else None
        start = time.perf_counter()
        try:
            move = agents[p].step(*helpers.copy_state(board, reserves), p, 3 - p)
            error = None
        except Exception as exc:                                 # an exception is a strike
            move, error = None, exc
        spent = time.perf_counter() - start
        slowest[p] = max(slowest[p], spent)
        if sample is not None:
            searcher = getattr(agents[p], "searcher", None)
            searched = searcher is not None and getattr(searcher, "depth_reached", 0) > 0
            samples.append((p, sample, float(searcher.best_score) if searched else None))
        # A late move is a strike, except for an engine given more time on purpose (the oracle).
        late = spent > STEP_TIME_LIMIT and (engines[p].movetime or STEP_TIME_LIMIT) <= STEP_TIME_LIMIT \
            and engines[p].nodes is None
        if error is not None or late or not helpers.check_move_validity(board, reserves, p, move):
            strikes[p] += 1
            if strikes[p] > MAX_STRIKES:
                return dict(winner=3 - p, reason="forfeit", plies=ply, strikes=strikes, slowest=slowest,
                            samples=samples)
            move = helpers.random_move(board, reserves, p, np.random.default_rng(rng.randrange(1 << 30)))
        if on_move is not None:
            on_move(board, reserves, ply, move)
        helpers.execute_move(board, reserves, p, move)
        ply += 1
        over, winner, reason = helpers.check_endgame(board, reserves, 3 - p, ply)
        if over:
            return dict(winner=winner, reason=reason, plies=ply, strikes=strikes, slowest=slowest,
                        samples=samples)


def play_pair(engine_a, engine_b, cell, removed, opening, rng, record=None):
    """Play the same start and opening twice, A as player 1 then as player 2.
    Returns (score of A over the two games: 0, 0.5, ..., 2, [the two game dicts])."""
    games, score = [], 0.0
    for a_seat in (1, 2):
        first, second = (engine_a, engine_b) if a_seat == 1 else (engine_b, engine_a)
        game = play_game(first, second, cell, removed, opening, rng, record)
        game["a_seat"] = a_seat
        score += 1.0 if game["winner"] == a_seat else 0.5 if game["winner"] == 0 else 0.0
        games.append(game)
    return score, games


# ------------------------------------------------------------------------------- statistics

def elo(score):
    """Return the Elo difference for an average score in (0, 1)."""
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / score - 1.0)


def pair_stats(pair_scores):
    """Return (mean score, Elo, Elo low, Elo high, LOS) from the scores of game pairs (0..2).

    Pairs, not games, are the independent samples: both games of a pair share a start, so their
    results are correlated. The interval is a 95% normal approximation. LOS is the probability
    that A is really stronger."""
    n = len(pair_scores)
    if n == 0:
        return 0.5, 0.0, 0.0, 0.0, 0.5
    x = [s / 2.0 for s in pair_scores]
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / max(n - 1, 1)
    se = math.sqrt(var / n) if n > 1 else 0.5
    if se > 0:
        los = 0.5 * (1 + math.erf((mean - 0.5) / (se * math.sqrt(2))))
    else:
        los = 0.5 if mean == 0.5 else float(mean > 0.5)
    return mean, elo(mean), elo(mean - 1.96 * se), elo(mean + 1.96 * se), los
