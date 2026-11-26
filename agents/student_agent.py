"""Student agent: edit ONLY this file.

The bot searches ahead with alpha-beta and scores the positions it stops at. The file has five parts:

  Lines         lookup tables for the winning lines
  Board         the position, the moves, and who can win right now
  Evaluator     how good a position is
  Searcher      alpha-beta with iterative deepening
  StudentAgent  the entry point called by the game

A position ("state") is six 16-bit numbers (S1, M1, L1, S2, M2, L2): one per player and size, with
bit r * 4 + c set when that piece is on cell (r, c), visible or covered. A cell, or a group of cells,
is therefore a number too. Inside this file the players are 0 and 1.
"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, LINES
from constants import *
import numpy as np
import time

# How much each idea is worth. Every term is (ours - theirs).
WEIGHTS = {
    "visible": 2.0,          # each piece of ours that is on top
    "line_2": 1.0,           # a line two pieces short of winning and nothing in the way
    "threat_open": 10.0,     # one piece short of winning, last square empty
    "threat_cover": 5.0,     # one piece short, last square held by a piece we can cover
}

ALL_CELLS = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
WIN_SCORE = 1_000_000.0
WIN_BOUND = 900_000.0        # beyond this, a score is a proven win or loss
INFINITY = 10_000_000.0
EXACT, LOWER, UPPER = 0, 1, 2
MAX_TABLE = 400_000          # positions remembered, to stay far below 500 MB
SAFETY_MARGIN = 0.3          # seconds of the time limit we do not use
MAX_DEPTH = 40


class OutOfTime(Exception):
    """Raised inside the search when the time for this move is used up."""


_BITS = {}


def bits(mask):
    """Return the single bits of `mask` as a tuple: bits(11) is (1, 2, 8)."""
    found = _BITS.get(mask)
    if found is None:
        found = _BITS[mask] = tuple(1 << i for i in range(mask.bit_length()) if mask >> i & 1)
    return found


# ------------------------------------------------------------------------------- lines

class Lines:
    """The winning lines. A set of lines is a number whose bit i stands for line i. Each table is
    indexed by a group of cells and gives a set of lines, so no loop over the board is needed."""

    def __init__(self):
        self.cells = [sum(1 << (r * BOARD_SIZE + c) for r, c in line) for line in LINES[WIN_LENGTH]]
        self.every = (1 << len(self.cells)) - 1
        groups = np.arange(ALL_CELLS + 1, dtype=np.int64)
        touch = np.zeros_like(groups)
        exactly = [np.zeros_like(groups) for _ in range(WIN_LENGTH + 1)]
        for i, line in enumerate(self.cells):
            count = sum((groups >> b & 1) for b in range(BOARD_SIZE * BOARD_SIZE) if line >> b & 1)
            touch |= (count > 0).astype(np.int64) << i
            for k in range(WIN_LENGTH + 1):
                exactly[k] |= (count == k).astype(np.int64) << i
        self.touch = touch.tolist()                            # lines with at least one of the cells
        self.two_short = exactly[WIN_LENGTH - 2].tolist()      # two cells missing
        self.one_short = exactly[WIN_LENGTH - 1].tolist()      # one cell missing
        self.full = exactly[WIN_LENGTH].tolist()               # complete lines
        self._groups = {}

    def in_set(self, line_set):
        """Return the cells of each line in the set."""
        found = self._groups.get(line_set)
        if found is None:
            found = self._groups[line_set] = tuple(
                line for i, line in enumerate(self.cells) if line_set >> i & 1)
        return found


_LINES = []


def get_lines():
    """Return the tables, built only once per process."""
    if not _LINES:
        _LINES.append(Lines())
    return _LINES[0]


# ------------------------------------------------------------------------------- board

class Board:
    """What stays the same during a game (obstacle, piece counts), and the rules on a state."""

    def __init__(self):
        self.lines = get_lines()
        self.obstacle = 0
        self.live = self.lines.every          # lines that do not go through the obstacle
        self.totals = (0, 0, 0)               # pieces each player has, on the board or in hand

    def load(self, board, reserves):
        """Return the state for the game's own arrays."""
        state, self.obstacle = [0] * 6, 0
        for r, row in enumerate(board.tolist()):
            for c, stack in enumerate(row):
                cell = 1 << (r * BOARD_SIZE + c)
                if stack[0] == OBSTACLE:
                    self.obstacle = cell
                    continue
                for size, owner in enumerate(stack):
                    if owner != EMPTY:
                        state[3 * (owner - 1) + size] |= cell
        self.live = self.lines.every & ~self.lines.touch[self.obstacle]
        self.totals = tuple(int(reserves[1][s]) + state[s].bit_count() for s in range(NUM_SIZES))
        return tuple(state)

    @staticmethod
    def view(state):
        """Return, for player 0 then player 1:
        (visible pieces as (S, M, L), all visible pieces,
         visible pieces lying on an opponent piece, visible pieces lying on an own piece)."""
        s1, m1, l1, s2, m2, l2 = state
        larges, mediums = l1 | l2, m1 | m2
        no_large = ~larges
        no_cover = no_large & ~mediums
        vs1, vm1, vs2, vm2 = s1 & no_cover, m1 & no_large, s2 & no_cover, m2 & no_large
        under1 = m1 | (s1 & ~mediums)         # player 0 is right below a large here
        under2 = m2 | (s2 & ~mediums)
        return (((vs1, vm1, l1), vs1 | vm1 | l1, (l1 & under2) | (vm1 & s2), (l1 & under1) | (vm1 & s1)),
                ((vs2, vm2, l2), vs2 | vm2 | l2, (l2 & under1) | (vm2 & s1), (l2 & under2) | (vm2 & s2)))

    def hand(self, state, p):
        """Return how many (S, M, L) player p still has in hand."""
        small, medium, large = state[3 * p:3 * p + 3]
        totals = self.totals
        return (totals[0] - small.bit_count(), totals[1] - medium.bit_count(), totals[2] - large.bit_count())

    @staticmethod
    def play(state, p, move):
        """Return the state after the move (source cell or 0 for the hand, target cell, size)."""
        src, dest, size = move
        i = 3 * p + size
        return state[:i] + ((state[i] & ~src) | dest,) + state[i + 1:]

    def pins(self, covers_opp, opp_top):
        """Return [(cell, line)]: lifting our piece off `cell` completes the opponent's `line`."""
        found = []
        for line in self.lines.in_set(self.lines.one_short[opp_top] & self.live):
            cell = line & ~opp_top
            if cell & covers_opp:
                found.append((cell, line))
        return found

    def moves(self, state, p, view):
        """Return the legal moves of p, without those that complete an opponent line."""
        visible, top, covers_opp, _ = view[p]
        opp_visible, opp_top, _, _ = view[1 - p]
        empty = ALL_CELLS & ~(top | opp_top | self.obstacle)
        on_small = empty | visible[SMALL] | opp_visible[SMALL]
        allowed = (empty, on_small, on_small | visible[MEDIUM] | opp_visible[MEDIUM])
        pins = self.pins(covers_opp, opp_top)
        hand = self.hand(state, p)
        found = []
        for size in (LARGE, MEDIUM, SMALL):
            if hand[size]:
                found += [(0, dest, size) for dest in bits(allowed[size])]
            if ALLOW_MOVES:
                for src in bits(visible[size]):
                    targets = allowed[size] & ~src
                    for cell, line in pins:
                        if src == cell:
                            targets &= line            # it must block the line it reveals
                    found += [(src, dest, size) for dest in bits(targets)]
        return found

    @staticmethod
    def can_fill(line, target, side, opp_visible, hand, pins):
        """Return True if this player can put a piece on `target`, the last cell of `line`, this turn.
        A piece on the board counts if it is not needed in the line (or leaves one of our own behind)
        and is not pinned."""
        visible, _, _, covers_own = side
        for size in (LARGE, MEDIUM, SMALL):
            if target & opp_visible[size]:
                return False                           # nothing left that is bigger
            if hand[size]:
                return True
            if ALLOW_MOVES:
                pieces = visible[size] & (~line | covers_own)
                for cell, pin_line in pins:
                    if not target & pin_line:
                        pieces &= ~cell
                if pieces:
                    return True
        return False

    def threats(self, state, p, view):
        """Return the cells that complete a line for p this turn, one per line. Not empty means that
        p, to move, wins."""
        side, (opp_visible, opp_top, _, _) = view[p], view[1 - p]
        top = side[1]
        short = self.lines.one_short[top] & self.live
        if not short:
            return ()
        pins, hand = self.pins(side[2], opp_top), self.hand(state, p)
        found = []
        for line in self.lines.in_set(short):
            target = line & ~top
            if self.can_fill(line, target, side, opp_visible, hand, pins):
                found.append(target)
        return found


# ------------------------------------------------------------------------------- evaluation

class Evaluator:
    """Scores a position. Every term counts visible pieces only."""

    def __init__(self, board, weights):
        self.board, self.lines, self.weights = board, board.lines, weights

    def evaluate(self, state, p, view):
        """Return how good the position is for p."""
        return self.score_side(state, p, view) - self.score_side(state, 1 - p, view)

    def score_side(self, state, p, view):
        """Return the score of player p alone."""
        w, lines = self.weights, self.lines
        top, opp_top = view[p][1], view[1 - p][1]
        unblocked = self.board.live & ~lines.touch[opp_top]
        score = (w["visible"] * top.bit_count()
                 + w["line_2"] * (lines.two_short[top] & unblocked).bit_count())
        for target in self.board.threats(state, p, view):
            score += w["threat_cover"] if target & opp_top else w["threat_open"]
        return score


# ------------------------------------------------------------------------------- search

class Searcher:
    """Negamax with alpha-beta: every score is seen from the player to move.

    alpha: the score we are already sure of. beta: what the opponent already has elsewhere; once a
    move reaches it, the opponent will not allow this position, so we stop looking (a cutoff)."""

    def __init__(self, board, evaluator):
        self.board, self.evaluator = board, evaluator
        self.table = ({}, {})                  # positions already searched, one per player to move
        self.history = {}                      # how often each move caused a cutoff
        self.nodes, self.depth_reached, self.best_score, self.best_move = 0, 0, 0.0, None

    def start_turn(self, game_ply, deadline):
        """Prepare for a new turn. game_ply: how many turns the game has had so far."""
        self.game_ply, self.deadline = game_ply, deadline
        self.nodes, self.depth_reached, self.best_score, self.best_move = 0, 0, 0.0, None
        self.history = {move: n // 4 for move, n in self.history.items() if n >= 4}
        self.near_cap = game_ply + 20 >= MAX_PLIES
        if self.near_cap:
            self.forget()

    def forget(self):
        """Clear the table. Close to the last ply, a score also depends on the plies left."""
        self.table[0].clear()
        self.table[1].clear()

    def choose(self, state, p, max_depth=MAX_DEPTH):
        """Return the best move found, searching depth 1, 2, 3, ... until time is up. None if every
        move loses at once."""
        moves = self.board.moves(state, p, self.board.view(state))
        if not moves:
            return None
        win = self.winning_move(state, p, moves)
        if win:
            return win
        self.best_move = moves[0]
        plies_left = MAX_PLIES - self.game_ply
        try:
            for depth in range(1, min(max_depth, plies_left) + 1):
                if depth == plies_left:
                    self.near_cap = True
                    self.forget()
                self.best_score = self.search(state, p, depth, -INFINITY, INFINITY, 0)
                self.depth_reached = depth
                if abs(self.best_score) > WIN_BOUND:
                    break                                      # proven win or loss
        except OutOfTime:
            pass                                               # best_move is still valid
        return self.best_move

    def winning_move(self, state, p, moves):
        """Return a move that wins at once, or None."""
        for move in moves:
            top = self.board.view(self.board.play(state, p, move))[p][1]
            if self.board.lines.full[top] & self.board.live:
                return move
        return None

    def search(self, state, p, depth, alpha, beta, ply):
        """Return the score of the state for p, to move, looking `depth` plies ahead. `ply` is the
        distance from the current position."""
        self.nodes += 1
        if time.perf_counter() >= self.deadline:
            raise OutOfTime
        if self.game_ply + ply >= MAX_PLIES:
            return 0.0                                         # draw
        view = self.board.view(state)
        if self.board.threats(state, p, view):
            return WIN_SCORE - ply - 1                         # p wins now; sooner scores higher
        if depth <= 0:
            return self.evaluator.evaluate(state, p, view)

        known, first_move = self.recall(state, p, depth, alpha, beta, ply)
        if known is not None and ply:
            return known
        moves = self.board.moves(state, p, view)
        if not moves:
            return self.score_without_moves(state, p, view, depth, alpha, beta, ply)
        self.sort_moves(moves, self.best_move if ply == 0 else first_move, view[1 - p][1])

        best, best_move, start_alpha = -INFINITY, None, alpha
        for move in moves:
            child = self.board.play(state, p, move)
            score = self.search_child(child, p, depth, alpha, beta, ply, best_move is None)
            if score > best:
                best, best_move = score, move
                if ply == 0:
                    self.best_move = move                      # trusted: the old best is tried first
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        self.history[move] = self.history.get(move, 0) + depth * depth
                        break
        self.remember(state, p, depth, start_alpha, beta, ply, best, best_move)
        return best

    def search_child(self, child, p, depth, alpha, beta, ply, first):
        """Return the score for p of moving to `child`. After the first move we expect no better, so
        we ask the cheaper question "is it above alpha?" and search fully only if it is."""
        if not first:
            score = -self.search(child, 1 - p, depth - 1, -alpha - 0.001, -alpha, ply + 1)
            if not alpha < score < beta:
                return score
        return -self.search(child, 1 - p, depth - 1, -beta, -alpha, ply + 1)

    def score_without_moves(self, state, p, view, depth, alpha, beta, ply):
        """Score a position where p has no move that does not lose at once."""
        if ALLOW_MOVES:
            return -(WIN_SCORE - ply - 1)
        if not self.board.moves(state, 1 - p, view):
            return 0.0                                         # nobody can place: draw
        return -self.search(state, 1 - p, depth - 1, -beta, -alpha, ply + 1)

    def sort_moves(self, moves, first_move, opp_top):
        """Put the most promising moves first: the remembered one, then captures and past cutoffs."""
        history = self.history.get

        def promise(move):
            if move == first_move:
                return INFINITY
            return history(move, 0) + (1500 if move[1] & opp_top else 0)

        moves.sort(key=promise, reverse=True)

    # -- the table of positions already searched

    def recall(self, state, p, depth, alpha, beta, ply):
        """Return (score or None, best move or None) remembered for this position."""
        entry = self.table[p].get(state)
        if entry is None:
            return None, None
        old_depth, kind, score, move = entry
        if old_depth == depth or (old_depth > depth and not self.near_cap):
            if score > WIN_BOUND:                              # wins are stored as seen from here
                score -= ply
            elif score < -WIN_BOUND:
                score += ply
            if kind == EXACT or (kind == LOWER and score >= beta) or (kind == UPPER and score <= alpha):
                return score, move
        return None, move

    def remember(self, state, p, depth, alpha, beta, ply, score, move):
        """Store the result of a search. Outside (alpha, beta) a score is only a bound."""
        kind = UPPER if score <= alpha else LOWER if score >= beta else EXACT
        if score > WIN_BOUND:
            score += ply
        elif score < -WIN_BOUND:
            score -= ply
        table = self.table[p]
        if len(table) >= MAX_TABLE // 2:
            table.clear()
        table[state] = (depth, kind, score, move)


# ------------------------------------------------------------------------------- the agent

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.board = Board()
        self.evaluator = Evaluator(self.board, WEIGHTS)
        self.searcher = Searcher(self.board, self.evaluator)
        self.margin = SAFETY_MARGIN
        self.turns = 0                     # our turns so far, to know how close the 100-ply cap is

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        deadline = time.perf_counter() + STEP_TIME_LIMIT - self.margin
        game_ply = min(2 * self.turns + player - 1, MAX_PLIES - 1)
        self.turns += 1
        self.searcher.start_turn(game_ply, deadline)
        move = self.searcher.choose(self.board.load(board, reserves), player - 1)
        if move is None:                                       # every move loses at once
            return get_valid_moves(board, reserves, player)[0]
        src, dest, size = move
        return Move(self.cell(src) if src else None, self.cell(dest), size)

    @staticmethod
    def cell(bit):
        """Return the (row, column) of a single-bit cell."""
        return divmod(bit.bit_length() - 1, BOARD_SIZE)

    def evaluate(self, board, reserves, player, opponent):
        """Return how good the board is for `player`: higher is better."""
        state = self.board.load(board, reserves)
        return self.evaluator.evaluate(state, player - 1, self.board.view(state))
