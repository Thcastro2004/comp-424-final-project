"""Student agent: edit ONLY this file.

The trainable version of the agent. training/export.py turns it into agents/student_agent.py by
replacing the MODEL block below with trained values. With the default MODEL block and the three
search ideas of STYLE turned off (repetition, extensions, traps; contempt 0 is raised to the floor
CONTEMPT_FLOOR) it evaluates exactly like training/versions/v1.py. training/versions/
core3-before-draws.py is this file before those three ideas.

The bot searches ahead with alpha-beta and scores the positions it stops at. The file has five parts:

  Lines         lookup tables for the winning lines
  Board         the position, the moves, and who can win right now
  Evaluator     how good a position is: 16 weighted features + an optional learned table per line
                + an optional small neural network (Network)
  Searcher      alpha-beta with iterative deepening, repeated positions scored as draws, one more
                ply when a line must be stopped, and a last look for trap moves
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
import base64
import random
import time

# --- MODEL START (training/export.py replaces everything down to MODEL END)
# Trained agent nn-spsa-0072 (nn-spsa): spsa-031500 + a network (32 hidden) fitted on 544572 positions; 15039 nodes (0.75x speed)
WEIGHTS = {
    'visible': 4.501,
    'line_1': -0.269,
    'line_2': 1.0,
    'threat_open': 2.7779,
    'threat_cover': 4.1495,
    'multi_threat': 1.4492,
    'large_top': 1.1834,
    'control': 0.1207,
    'large_control': 1.291,
    'gobbled': -0.3357,
    'self_covered': 0.1262,
    'hand_S': 3.0831,
    'hand_M': 4.2036,
    'hand_L': -0.4797,
    'pinned': -1.7647,
    'tempo': 1.3096,
}
STYLE = {'contempt': -2.747, 'max_depth': 40, 'error_rate': 0.0, 'error_margin': 15.0, 'seed': 0, 'repetition': True, 'extensions': True, 'traps': True}
PATTERNS = ''
NET = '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'
# --- MODEL END

# The opening book (training/book.py): positions up to symmetry -> the move to play. Each entry is
# "key:move" with base-36 numbers; see Book.
BOOK = ''

FEATURES = ("visible", "line_1", "line_2", "threat_open", "threat_cover", "multi_threat", "large_top",
            "control", "large_control", "gobbled", "self_covered", "hand_S", "hand_M", "hand_L", "pinned",
            "tempo")
SIDE_FEATURES = 15                   # every feature but tempo (the last) is computed for both players
PATTERN_KINDS = 3                    # edge rows/columns, inner rows/columns, diagonals
PATTERN_SIZE = 4096                  # 4 cells x 3 bits: 0 empty, 1-3 our S/M/L, 5-7 their S/M/L
# Network inputs, seen from the player to move: 6 x 16 piece bits (our S, M, L, their S, M, L, covered
# or not), pieces in hand one-hot (6 x 0..3), the obstacle cell one-hot (16).
NET_PIECES, NET_HAND, NET_OBSTACLE = 0, 96, 120
NET_INPUTS = 136

ALL_CELLS = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
WIN_SCORE = 1_000_000.0
WIN_BOUND = 900_000.0        # beyond this, a score is a proven win or loss
INFINITY = 10_000_000.0
EXACT, LOWER, UPPER = 0, 1, 2
MAX_TABLE = 400_000          # positions remembered, to stay far below 500 MB
EVAL_CACHE = 200_000         # evaluations remembered per player (about 40% of leaves repeat)
SAFETY_MARGIN = 0.3          # seconds of the time limit we do not use
MAX_DEPTH = 40
LMR_DEPTH = 3                # late move reductions from this depth on
LMR_AFTER = 4                # for the moves after the first 4
CONTEMPT_FLOOR = 1.0         # a repeated position must never look better than playing on
TRAP_SHARE = 0.2             # share of each move's time kept for looking for traps
TRAP_CANDIDATES = 6          # moves (the best included) checked for traps, from a 2-ply ranking
TRAP_MARGIN = 1.5            # how much worse than the best a trap move may score
TRAP_DEPTH = 2               # a reply "loses quickly" if we then win by force within this many plies
TRAP_GAIN = 0.1              # a trap move must make this much more of the replies lose than the best
# Practical play (Searcher.practical): how much worse than the best a move may score, by game phase.
PHASE_OPENING = 12           # plies 0-11: build a small, safe edge
PHASE_LATE = 30              # the last 30 plies: only clear chances
MARGIN_OPENING, MARGIN_MIDDLE, MARGIN_STALLED, MARGIN_LATE = 0.5, 1.5, 3.0, 1.0
STALL_TURNS = 4              # our last 4 turns without a better score than the 4 before: the game is stalling
WORSE = -2.0                 # below this score we play the best move only (solid, aim for the draw)
PLAUSIBLE = 6                # the opponent replies (by its own 2-ply ranking) checked for deep losses
REPLY_WEIGHTS = (0.35, 0.2, 0.12, 0.08, 0.06, 0.05)  # how likely each ranked reply is to be played
VCF_DEPTH = 3                # threat moves in a row a "deep" loss may need (see Searcher.vcf)
ROOT_VCF = 5                 # the same, when looking for our own forced win at the root
FREE_LINES = 0.0             # each open line without an opponent large, ours minus theirs (Evaluator.score)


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
        self.one_piece = exactly[1].tolist()                   # exactly one of the cells
        self.two_short = exactly[WIN_LENGTH - 2].tolist()      # two cells missing
        self.one_short = exactly[WIN_LENGTH - 1].tolist()      # one cell missing
        self.full = exactly[WIN_LENGTH].tolist()               # complete lines
        self.slots = self.pattern_slots()
        self._groups = {}

    @staticmethod
    def pattern_slots():
        """Return, for each line, where its pattern is read: (code, shift, kind). code 0 reads rows,
        1 columns, 2 diagonals (see Spread). Only for 4 in a row on 4 x 4; otherwise empty."""
        if BOARD_SIZE != 4 or WIN_LENGTH != 4:
            return []
        slots = []
        for line in LINES[4]:
            rows, cols = {r for r, _ in line}, {c for _, c in line}
            if len(rows) == 1:
                r = line[0][0]
                slots.append((0, 12 * r, 0 if r in (0, 3) else 1))
            elif len(cols) == 1:
                c = line[0][1]
                slots.append((1, 12 * c, 0 if c in (0, 3) else 1))
            else:
                slots.append((2, 0 if line[0] == (0, 0) else 12, 2))
        return slots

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


_SPREAD = []


def get_spread():
    """Return three tables that spread a 16-bit group of cells into 3-bit fields, one field per
    cell, so that one sum gives the contents of every cell at once:
      rows:      cell (r, c) -> field 4r + c   (row r is bits 12r .. 12r + 11)
      columns:   cell (r, c) -> field 4c + r   (column c is bits 12c .. 12c + 11)
      diagonals: (i, i) -> field i, (i, 3 - i) -> field 4 + i, other cells dropped."""
    if not _SPREAD:
        groups = np.arange(ALL_CELLS + 1, dtype=np.int64)
        tables = []
        for field in (lambda r, c: 4 * r + c, lambda r, c: 4 * c + r,
                      lambda r, c: r if r == c else 4 + r if c == 3 - r else None):
            out = np.zeros_like(groups)
            for r in range(4):
                for c in range(4):
                    f = field(r, c)
                    if f is not None:
                        out |= (groups >> (4 * r + c) & 1) << (3 * f)
            tables.append(out.tolist())
        _SPREAD.extend(tables)
    return _SPREAD


# ------------------------------------------------------------------------------- board

class Board:
    """What stays the same during a game (obstacle, piece counts), and the rules on a state."""

    def __init__(self):
        self.lines = get_lines()
        self.obstacle = 0
        self.live = self.lines.every          # lines that do not go through the obstacle
        self.totals = (0, 0, 0)               # pieces each player has, on the board or in hand
        self.control = ()                     # (k, cells that lie on exactly k open lines)
        self.pattern_lines = ()               # (code, shift, kind) of each open line

    def load(self, board, reserves):
        """Return the state for the game's own arrays."""
        state, obstacle = [0] * 6, 0
        for r, row in enumerate(board.tolist()):
            for c, stack in enumerate(row):
                cell = 1 << (r * BOARD_SIZE + c)
                if stack[0] == OBSTACLE:
                    obstacle = cell
                    continue
                for size, owner in enumerate(stack):
                    if owner != EMPTY:
                        state[3 * (owner - 1) + size] |= cell
        if obstacle != self.obstacle or not self.control:
            self.set_obstacle(obstacle)
        self.totals = tuple(int(reserves[1][s]) + state[s].bit_count() for s in range(NUM_SIZES))
        return tuple(state)

    def set_obstacle(self, obstacle):
        """Compute what depends on the obstacle: the open lines and the value of each square."""
        lines = self.lines
        self.obstacle = obstacle
        self.live = lines.every & ~lines.touch[obstacle]
        open_lines = lines.in_set(self.live)
        by_count = {}
        for i in range(BOARD_SIZE * BOARD_SIZE):
            k = sum(1 for line in open_lines if line >> i & 1)
            if k:
                by_count[k] = by_count.get(k, 0) | (1 << i)
        self.control = tuple(sorted(by_count.items()))
        self.pattern_lines = tuple(slot for i, slot in enumerate(lines.slots) if self.live >> i & 1)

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
    """Scores a position: the weighted features (ours - theirs) plus, if a table is loaded, the
    learned value of the pattern of every open line. Every term counts visible pieces only."""

    def __init__(self, board, weights):
        self.board, self.lines = board, board.lines
        self.patterns = None
        self.net = None
        self.free_lines = FREE_LINES
        self.weights = weights

    @property
    def weights(self):
        """The weights as a dict, feature name -> value."""
        return dict(zip(FEATURES, self.w))

    @weights.setter
    def weights(self, values):
        self.w = [float(values.get(name, 0.0)) for name in FEATURES]
        self.side_w = self.w[:SIDE_FEATURES]
        self.tempo = self.w[SIDE_FEATURES]
        self.active = tuple((i, w) for i, w in enumerate(self.side_w) if w)   # skip the zero weights
        # Features whose weight is 0 cost nothing to skip; v1's four are always computed.
        self.need_extra = any(self.side_w[i] for i in range(5, SIDE_FEATURES)) or self.w[1] != 0.0
        self.cache = ({}, {})                  # remembered evaluations, one table per player to move

    def set_patterns(self, table):
        """Load a pattern table: an array of PATTERN_KINDS x PATTERN_SIZE values, or None."""
        if table is None or not self.board.lines.slots:
            self.patterns = None
            return
        get_spread()
        self.patterns = [list(map(float, row)) for row in np.asarray(table, dtype=np.float64)]
        self.cache = ({}, {})

    def set_net(self, params):
        """Load a network (W1, b1, w2, b2) or None. See Network."""
        self.net = Network(*params) if params is not None else None
        self.cache = ({}, {})

    def evaluate(self, state, p, view):
        """Return how good the position is for p, to move. The search only evaluates positions
        where p cannot win at once, so p's own threats are not looked for (there are none).
        A position seen before is not evaluated again: within one game the score of a state
        never changes."""
        cache = self.cache[p]
        score = cache.get(state)
        if score is None:
            score = self.score(state, p, view)
            if len(cache) >= EVAL_CACHE:
                cache.clear()
            cache[state] = score
        return score

    def score(self, state, p, view):
        """Return the evaluation without the cache: the same sum as features() . weights, written
        out as differences in one pass because this is where the search spends most of its time."""
        board, lines = self.board, self.lines
        visible, top, gobbled, own_covered = view[p]
        opp_visible, opp_top, opp_gobbled, opp_own_covered = view[1 - p]
        live, touch, two_short = board.live, lines.touch, lines.two_short
        mine_open, theirs_open = live & ~touch[opp_top], live & ~touch[top]
        threats = board.threats(state, 1 - p, view)          # p, to move, has none (see above)
        covered = 0
        for target in threats:
            if target & top:
                covered += 1
        w = self.side_w
        score = (self.tempo + w[0] * (top.bit_count() - opp_top.bit_count())
                 + w[2] * ((two_short[top] & mine_open).bit_count() - (two_short[opp_top] & theirs_open).bit_count())
                 - w[3] * (len(threats) - covered) - w[4] * covered)
        if self.need_extra:
            one_piece = lines.one_piece
            large, opp_large = visible[LARGE], opp_visible[LARGE]
            control = large_control = 0
            for k, cells in board.control:
                control += k * ((top & cells).bit_count() - (opp_top & cells).bit_count())
                large_control += k * ((large & cells).bit_count() - (opp_large & cells).bit_count())
            mine, theirs = 3 * p, 3 - 3 * p                   # in hand: totals minus what is placed
            score += (w[1] * ((one_piece[top] & mine_open).bit_count() - (one_piece[opp_top] & theirs_open).bit_count())
                      - w[5] * (len(threats) >= 2)
                      + w[6] * (large.bit_count() - opp_large.bit_count())
                      + w[7] * control + w[8] * large_control
                      + w[9] * (gobbled.bit_count() - opp_gobbled.bit_count())
                      + w[10] * (own_covered.bit_count() - opp_own_covered.bit_count())
                      + w[11] * (state[theirs].bit_count() - state[mine].bit_count())
                      + w[12] * (state[theirs + 1].bit_count() - state[mine + 1].bit_count())
                      + w[13] * (state[theirs + 2].bit_count() - state[mine + 2].bit_count())
                      + w[14] * (len(board.pins(gobbled, opp_top)) - len(board.pins(opp_gobbled, top))))
        if self.free_lines:
            # A large can never be covered, so a line through an opponent large is closed until that
            # large moves away. With three larges each (a small or medium removed) a player can close
            # all 8 open lines and nobody can ever win: a fortress. The lines still free of
            # opponent larges are the ones we can still win on.
            score += self.free_lines * ((live & ~touch[opp_visible[LARGE]]).bit_count()
                                        - (live & ~touch[visible[LARGE]]).bit_count())
        if self.patterns is not None:
            score += self.pattern_score(view, p)
        if self.net is not None:
            score += self.net.score(state, p, board)
        return score

    def side(self, state, p, view, to_move=False):
        """Return the features of player p alone, in FEATURES order (without tempo). to_move:
        p is to move and has already been found unable to win at once, so p has no threats."""
        lines, board = self.lines, self.board
        visible, top, covers_opp, covers_own = view[p]
        opp_top = view[1 - p][1]
        unblocked = board.live & ~lines.touch[opp_top]
        threats = () if to_move else board.threats(state, p, view)
        covered = sum(1 for target in threats if target & opp_top)
        found = [top.bit_count(), 0, (lines.two_short[top] & unblocked).bit_count(),
                 len(threats) - covered, covered]
        if not self.need_extra:
            return found
        large = visible[LARGE]
        control = large_control = 0
        for k, cells in board.control:
            control += k * (top & cells).bit_count()
            large_control += k * (large & cells).bit_count()
        hand = board.hand(state, p)
        found[1] = (lines.one_piece[top] & unblocked).bit_count()
        found += [1 if len(threats) >= 2 else 0, large.bit_count(), control, large_control,
                  covers_opp.bit_count(), covers_own.bit_count(), hand[0], hand[1], hand[2],
                  len(board.pins(covers_opp, opp_top))]
        return found

    def codes(self, view, p):
        """Return the contents of every cell as 3-bit fields, read by rows, columns and diagonals,
        seen from p: 0 empty, 1-3 p's top S/M/L, 5-7 the opponent's."""
        (s, m, l), _, _, _ = view[p]
        (os_, om, ol), _, _, _ = view[1 - p]
        return [sp[s] + 2 * sp[m] + 3 * sp[l] + 5 * sp[os_] + 6 * sp[om] + 7 * sp[ol] for sp in get_spread()]

    def pattern_score(self, view, p):
        """Return the sum of the learned values of the patterns of the open lines."""
        codes, table, total = self.codes(view, p), self.patterns, 0.0
        for code, shift, kind in self.board.pattern_lines:
            total += table[kind][(codes[code] >> shift) & 4095]
        return total

    def features(self, state, p, view):
        """Return (linear features, pattern indices) of the position for p, to move: the
        differences (ours - theirs) in FEATURES order, and kind * 4096 + pattern for every open
        line. Used by the training scripts to learn the weights and the tables."""
        saved = self.need_extra
        self.need_extra = True
        mine, theirs = self.side(state, p, view), self.side(state, 1 - p, view)
        self.need_extra = saved
        linear = [a - b for a, b in zip(mine, theirs)] + [1.0]
        patterns = []
        if self.board.pattern_lines:
            codes = self.codes(view, p)
            patterns = [kind * PATTERN_SIZE + ((codes[code] >> shift) & 4095)
                        for code, shift, kind in self.board.pattern_lines]
        return linear, patterns


class Network:
    """A small neural network added to the evaluation: 136 on/off inputs -> H hidden units (ReLU)
    -> 1 number. The inputs, seen from the player to move: every piece on every cell (covered or
    not), the pieces in hand and the obstacle. It is trained to correct what the weights and the
    pattern table get wrong (training/jobs.py, network).

    Multiplying 136 inputs by the first layer at every position would be slow in Python, so the
    first layer is regrouped once: the position is 12 bytes (6 kinds of piece x 2 halves of the
    board), and for every byte value the sum of the rows of its set bits is stored. A position then
    costs 19 row lookups and one sum (the bias is one more row)."""

    BIAS = 3112

    def __init__(self, W1, b1, w2, b2):
        W1 = np.asarray(W1, dtype=np.float64)
        byte_bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.float64)    # 256 x 8
        rows = [byte_bits @ W1[NET_PIECES + 16 * kind + 8 * half:NET_PIECES + 16 * kind + 8 * half + 8]
                for kind in range(6) for half in range(2)]                                 # 12 x (256 x H)
        rows += [W1[NET_HAND:NET_HAND + 24], W1[NET_OBSTACLE:NET_OBSTACLE + 16],
                 np.asarray(b1, dtype=np.float64)[None, :]]
        self.table = np.vstack(rows)                                                      # 3113 x H
        self.w2, self.b2 = np.asarray(w2, dtype=np.float64), float(b2)
        self.take, self.add, self.relu = self.table.take, np.add.reduce, np.maximum      # fewer lookups per call

    def score(self, state, p, board):
        """Return the network's correction for the position, seen from p (to move)."""
        o, t = 3 * p, 3 - 3 * p
        a, b, c, d, e, f = state[o], state[o + 1], state[o + 2], state[t], state[t + 1], state[t + 2]
        s, m, l = board.totals
        rows = [a & 255, 256 + (a >> 8), 512 + (b & 255), 768 + (b >> 8), 1024 + (c & 255), 1280 + (c >> 8),
                1536 + (d & 255), 1792 + (d >> 8), 2048 + (e & 255), 2304 + (e >> 8), 2560 + (f & 255),
                2816 + (f >> 8), 3072 + s - a.bit_count(), 3076 + m - b.bit_count(), 3080 + l - c.bit_count(),
                3084 + s - d.bit_count(), 3088 + m - e.bit_count(), 3092 + l - f.bit_count(), self.BIAS]
        if board.obstacle:
            rows.append(3096 + board.obstacle.bit_length() - 1)
        hidden = self.add(self.take(rows, 0))
        self.relu(hidden, 0.0, hidden)
        return float(hidden.dot(self.w2)) + self.b2


def net_inputs(state, p, board):
    """Return the indices of the network inputs that are on, for p to move (the training scripts
    use it; the agent itself reads the same inputs through Network.score)."""
    o, t = 3 * p, 3 - 3 * p
    on = [NET_PIECES + 16 * kind + i for kind, group in enumerate(state[o:o + 3] + state[t:t + 3])
          for i in range(16) if group >> i & 1]
    hands = board.hand(state, p) + board.hand(state, 1 - p)
    on += [NET_HAND + 4 * kind + count for kind, count in enumerate(hands)]
    if board.obstacle:
        on.append(NET_OBSTACLE + board.obstacle.bit_length() - 1)
    return on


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
        self.contempt, self.root = CONTEMPT_FLOOR, 0
        self.repetition, self.extensions, self.traps = True, True, True
        self.seen = set()                      # (state, player to move) of every position of the game
        self.path = set()                      # the same, for the positions on the current search line
        self.ext_limit = 0                     # no extension at or beyond this distance from the root
        self.practical_play = True             # choose among sound moves the one hardest to answer
        self.scores = []                       # the search score of each of our turns, for stalls
        self.vcf_memo = {}

    def start_turn(self, game_ply, deadline):
        """Prepare for a new turn. game_ply: how many turns the game has had so far."""
        self.game_ply, self.deadline = game_ply, deadline
        self.nodes, self.depth_reached, self.best_score, self.best_move = 0, 0, 0.0, None
        self.history = {move: n // 4 for move, n in self.history.items() if n >= 4}
        self.vcf_memo = {}
        self.near_cap = game_ply + 20 >= MAX_PLIES
        if self.near_cap:
            self.forget()

    def forget(self):
        """Clear the table. Close to the last ply, a score also depends on the plies left."""
        self.table[0].clear()
        self.table[1].clear()

    def draw(self, p):
        """Return the score of a draw for p: below 0 for us when we play for a win (contempt > 0)."""
        return -self.contempt if p == self.root else self.contempt

    def saw(self, state, p):
        """Note that the game reached this position with p to move."""
        self.seen.add((state, p))

    def choose(self, state, p, max_depth=MAX_DEPTH):
        """Return the best move found, searching depth 1, 2, 3, ... until time is up. None if every
        move loses at once."""
        self.root = p
        moves = self.board.moves(state, p, self.board.view(state))
        if not moves:
            return None
        win = self.winning_move(state, p, moves)
        if win:
            self.best_score = WIN_SCORE
            return win
        self.best_move = moves[0]
        plies_left = MAX_PLIES - self.game_ply
        deadline = self.deadline
        if self.traps:                                         # keep a share of the time for traps
            now = time.perf_counter()
            self.deadline = now + (deadline - now) * (1 - TRAP_SHARE)
        try:
            for depth in range(1, min(max_depth, plies_left) + 1):
                if depth == plies_left:
                    self.near_cap = True
                    self.forget()
                self.path.clear()
                self.ext_limit = 2 * depth
                self.best_score = self.search(state, p, depth, -INFINITY, INFINITY, 0)
                self.depth_reached = depth
                if abs(self.best_score) > WIN_BOUND:
                    break                                      # proven win or loss
        except OutOfTime:
            pass                                               # best_move is still valid
        self.deadline = deadline
        if self.practical_play and abs(self.best_score) < WIN_BOUND:
            self.scores.append(self.best_score)
            try:
                forced = self.forcing_win(state, p)
            except OutOfTime:
                forced = None
            if forced is not None:
                self.best_move = forced
                return forced
            if self.depth_reached >= 3:
                self.best_move = self.practical(state, p, self.best_move)
        elif self.traps and abs(self.best_score) < WIN_BOUND and self.depth_reached >= 3:
            self.best_move = self.trappiest(state, p, self.best_move)
        return self.best_move

    # -- practical play: which sound move is hardest for the opponent to answer

    def stalled(self):
        """True if our last STALL_TURNS search scores are no better than the STALL_TURNS before them
        (plus a little noise): we are not making progress, so the game is heading for a draw."""
        s, n = self.scores, STALL_TURNS
        return len(s) >= 2 * n and max(s[-n:]) <= max(s[-2 * n:-n]) + 0.5

    def open_lines(self, state, p):
        """Return the open lines without a large of the other player on them: (for p, for 1 - p).
        A large can never be covered, so these are the only lines a player can still win on soon."""
        board, touch = self.board, self.board.lines.touch
        return ((board.live & ~touch[state[3 * (1 - p) + LARGE]]).bit_count(),
                (board.live & ~touch[state[3 * p + LARGE]]).bit_count())

    def margin(self, state, p):
        """Return how much worse than the best move (by the search) a move may score and still be
        chosen for being harder to answer.

        It depends on the game phase: small in the opening (keep a small, safe edge), larger in the
        middle game, where there is still time to create a weakness and exploit it, and larger
        again when the game is stalling (heading for a draw); small in the late game (take only
        clear chances). It is scaled by how dangerous the position is for us: with no open line
        left free of our larges (our fortress is complete) the opponent can hardly win, so giving
        up a little evaluation costs nothing; with many free lines the position is sharp and a
        concession can lose. When we are worse we play the best move (a draw is a good result)."""
        if self.best_score < WORSE:
            return 0.0
        plies_left = MAX_PLIES - self.game_ply
        if self.game_ply < PHASE_OPENING:
            base = MARGIN_OPENING
        elif plies_left <= PHASE_LATE:
            base = MARGIN_LATE
        else:
            base = MARGIN_STALLED if self.stalled() else MARGIN_MIDDLE
        danger = self.open_lines(state, p)[1]
        return base * (1.0 if danger == 0 else 0.5 if danger <= 2 else 0.2)

    def forcing_win(self, state, p):
        """Return a move that wins by a chain of threats (see vcf) the main search did not see, or None.
        Uses at most a third of the time left."""
        now = time.perf_counter()
        deadline, self.deadline = self.deadline, now + (self.deadline - now) / 3
        try:
            for depth in range(2, ROOT_VCF + 1):
                move = self.vcf(state, p, depth, 0)
                if move is not None:
                    return move
        finally:
            self.deadline = deadline
        return None

    def vcf(self, state, p, depth, ply):
        """Return a move with which p (to move, and unable to win at once) forces a win by making a
        threat on every move, using at most `depth` such moves, or None ("victory by continuous
        forcing", as in gomoku). The opponent may answer each threat in any way; every answer that
        does not stop it loses at once, so only the few that do are followed. This looks much
        deeper than the full search, because the moves of both sides are so few."""
        key = (state, p, depth)
        memo = self.vcf_memo
        if key in memo:
            return memo[key]
        if time.perf_counter() >= self.deadline:
            raise OutOfTime
        board, found = self.board, None
        if self.game_ply + ply + 2 < MAX_PLIES:               # the winning move must come before the cap
            for move in board.moves(state, p, board.view(state)):
                child = board.play(state, p, move)
                view = board.view(child)
                if not board.threats(child, p, view) or board.threats(child, 1 - p, view):
                    continue                                   # no threat, or the opponent wins first
                self.nodes += 1
                alive = []
                for reply in board.moves(child, 1 - p, view):
                    after = board.play(child, 1 - p, reply)
                    if not board.threats(after, p, board.view(after)):
                        alive.append(after)                    # this reply stops every threat
                if alive and (depth <= 1 or len(alive) > 8):
                    continue
                if all(self.vcf(after, p, depth - 1, ply + 2) is not None for after in alive):
                    found = move
                    break
        if len(memo) >= EVAL_CACHE:
            memo.clear()
        memo[key] = found
        return found

    def loses(self, after, p, deep):
        """True if the opponent's reply that led to `after` (p to move) loses by force: p wins at
        once, within 2 plies by the search, or (deep) by a chain of threats."""
        if self.search(after, p, TRAP_DEPTH, WIN_BOUND, WIN_BOUND + 1, 2) > WIN_BOUND:
            return True
        return deep and self.vcf(after, p, VCF_DEPTH, 2) is not None

    def practical(self, state, p, best):
        """Return `best`, or a move that is nearly as good against the best defence but harder to
        answer in practice.

        Each candidate move gets two judgements:
          1. How good is it against the best defence? It must pass the full search at the depth
             reached minus one with a score above best - margin() (the margin depends on the phase).
          2. How hard is it to answer? The opponent's replies are ranked the way a shallow player
             would see them (a 2-ply search). A reply "loses" if we then win by force: within 2
             plies, or for the PLAUSIBLE replies the opponent likes most, by a chain of threats up to
             VCF_DEPTH moves long, far beyond what most opponents see. The difficulty is the chance
             that the opponent plays a losing reply: the replies it likes most weigh most
             (REPLY_WEIGHTS), the others share what is left.
        The move with the highest difficulty wins if it beats the best move's by TRAP_GAIN. The
        opponent's own forcing wins are checked too: a candidate after which the opponent wins by
        a chain of threats is dropped (the best one included, if another candidate is safe).
        Uses the time the main search left (TRAP_SHARE); stops with what it has when time is up."""
        self.path.clear()
        self.ext_limit = TRAP_DEPTH + 4
        board, margin = self.board, self.margin(state, p)
        threshold = self.best_score - margin
        depth = max(1, self.depth_reached - 1)
        found = []                                             # (difficulty, safe, move)
        try:
            others = [move for _, move in self.ranked(state, p, 2) if move != best]
            for move in [best] + others[:TRAP_CANDIDATES - 1]:
                child = board.play(state, p, move)
                if move != best:                               # is it nearly as good as the best?
                    if margin <= 0:
                        break
                    score = -self.search(child, 1 - p, depth, -threshold - 0.001, -threshold, 1)
                    if score <= threshold:
                        continue
                safe = self.vcf(child, 1 - p, VCF_DEPTH, 1) is None
                replies = board.moves(child, 1 - p, board.view(child))
                if not replies:
                    continue
                ranked = []                                    # the opponent's 2-ply view of each reply
                for reply in replies:
                    after = board.play(child, 1 - p, reply)
                    ranked.append((self.search(after, p, 1, -INFINITY, INFINITY, 2), after))
                ranked.sort(key=lambda item: item[0])          # the opponent's favourite first
                rest = (1.0 - sum(REPLY_WEIGHTS[:len(ranked)])) / max(1, len(ranked) - len(REPLY_WEIGHTS))
                difficulty = 0.0
                for i, (_, after) in enumerate(ranked):
                    if self.loses(after, p, i < PLAUSIBLE):
                        difficulty += REPLY_WEIGHTS[i] if i < len(REPLY_WEIGHTS) else rest
                found.append((difficulty, safe, move))
        except OutOfTime:
            pass
        if not found or found[0][2] != best:
            return best                                        # not even the best was measured
        safe = [item for item in found if item[1]]
        if not safe:
            return best
        base = found[0][0] if found[0][1] else -1.0            # an unsafe best is beaten by any safe move
        difficulty, _, move = max(safe, key=lambda item: item[0])   # ties keep the earlier (better) move
        return move if difficulty >= base + TRAP_GAIN or base < 0 else best

    def ranked(self, state, p, depth=2):
        """Return [(score, move)] for every move, best first, from a shallow search."""
        self.path.clear()
        scored = []
        for move in self.board.moves(state, p, self.board.view(state)):
            child = self.board.play(state, p, move)
            scored.append((-self.search(child, 1 - p, depth - 1, -INFINITY, INFINITY, 1), move))
        scored.sort(key=lambda item: -item[0])
        return scored

    def trappiest(self, state, p, best):
        """Return `best`, or a move almost as good after which clearly more of the opponent's replies
        lose quickly.

        Minimax assumes the opponent always finds the best reply, so it never prefers a move that
        sets a trap. Weaker players do fall into a loss they cannot see: a reply "loses quickly"
        when we then have a forced win within TRAP_DEPTH plies (with 2: a move that leaves two
        winning threats at once). A move other than `best` must first pass the full-depth search
        with a score above best - TRAP_MARGIN, so against perfect play we give up at most that.
        Uses the time the main search left (TRAP_SHARE); stops with what it has when time is up."""
        self.path.clear()
        self.ext_limit = TRAP_DEPTH + 4
        board, threshold = self.board, self.best_score - TRAP_MARGIN
        depth = max(1, self.depth_reached - 1)
        found = []                                             # (share of replies that lose, move)
        try:
            others = [move for _, move in self.ranked(state, p, 2) if move != best]
            for move in [best] + others[:TRAP_CANDIDATES - 1]:
                child = board.play(state, p, move)
                if move != best:                               # is it nearly as good as the best?
                    score = -self.search(child, 1 - p, depth, -threshold - 0.001, -threshold, 1)
                    if score <= threshold:
                        continue
                replies = board.moves(child, 1 - p, board.view(child))
                if not replies:
                    continue
                losing = 0
                for reply in replies:
                    after = board.play(child, 1 - p, reply)
                    if self.search(after, p, TRAP_DEPTH, WIN_BOUND, WIN_BOUND + 1, 2) > WIN_BOUND:
                        losing += 1
                found.append((losing / len(replies), move))
        except OutOfTime:
            pass
        if not found or found[0][1] != best:
            return best                                        # not even the best was measured
        share, move = max(found, key=lambda item: item[0])     # ties keep the earlier (better) move
        return move if share >= found[0][0] + TRAP_GAIN else best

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
            return self.draw(p)
        view = self.board.view(state)
        if self.board.threats(state, p, view):
            return WIN_SCORE - ply - 1                         # p wins now; sooner scores higher
        key = (state, p)
        if ply and self.repetition and (key in self.seen or key in self.path):
            return self.draw(p)                                # going round in circles gains nothing
        # Threat extension: if the opponent could complete a line next turn, every move here is a
        # forced reply, so look one ply further (also at the horizon) instead of stopping mid-fight.
        forced = (self.extensions and ply < self.ext_limit
                  and bool(self.board.threats(state, 1 - p, view)))
        if forced:
            depth += 1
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
        opp_top = view[1 - p][1]
        self.path.add(key)
        for index, move in enumerate(moves):
            child = self.board.play(state, p, move)
            # Late move reduction: a quiet move far down the order is first searched one ply less
            # deep; only if it then looks better than what we have is it searched fully.
            reduce = ply and not forced and depth >= LMR_DEPTH and index >= LMR_AFTER and not move[1] & opp_top
            if reduce:
                score = -self.search(child, 1 - p, depth - 2, -alpha - 0.001, -alpha, ply + 1)
                if score <= alpha:
                    best = max(best, score)                    # still an upper bound for this node
                    continue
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
        self.path.discard(key)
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
            return self.draw(p)                                # nobody can place: draw
        return -self.search(state, 1 - p, depth - 1, -beta, -alpha, ply + 1)

    def sort_moves(self, moves, first_move, opp_top):
        """Put the most promising moves first: the remembered one, then captures and past cutoffs."""
        history = self.history.get
        moves.sort(key=lambda move: history(move, 0) + (1500 if move[1] & opp_top else 0), reverse=True)
        if first_move is not None and first_move in moves and moves[0] != first_move:
            moves.remove(first_move)
            moves.insert(0, first_move)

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


# ------------------------------------------------------------------------------- opening book

# The 8 symmetries of the square, as maps of a cell (r, c). The second half are the reflections.
SYMMETRIES = (lambda r, c: (r, c), lambda r, c: (c, 3 - r), lambda r, c: (3 - r, 3 - c), lambda r, c: (3 - c, r),
              lambda r, c: (r, 3 - c), lambda r, c: (3 - r, c), lambda r, c: (c, r), lambda r, c: (3 - c, 3 - r))
INVERSE = (0, 3, 2, 1, 4, 5, 6, 7)    # SYMMETRIES[INVERSE[t]] undoes SYMMETRIES[t]


class Book:
    """The opening book: the move to play in a position, prepared offline (training/book.py).

    A rotated or mirrored position is the same position, so every position is stored once, in its
    canonical form: of its 8 images under the symmetries, the smallest (obstacle, state) tuple.
    Its key also holds the player to move and the piece totals (which size was removed). To use
    an entry, the stored move is mapped back by the inverse of the symmetry that made the position
    canonical. A cell group is mapped one byte at a time (two lookups)."""

    def __init__(self, text):
        self.low, self.high = [], []
        for f in SYMMETRIES:
            lo, hi = [0] * 256, [0] * 256
            for i in range(16):
                r, c = f(i // 4, i % 4)
                bit = 1 << (r * 4 + c)
                for b in range(256):
                    if i < 8 and b >> i & 1:
                        lo[b] |= bit
                    if i >= 8 and b >> (i - 8) & 1:
                        hi[b] |= bit
            self.low.append(lo)
            self.high.append(hi)
        self.moves = {}
        if BOARD_SIZE != 4:
            return
        for entry in text.split():
            key, move = entry.split(":")
            self.moves[tuple(int(x, 36) for x in key.split("."))] = tuple(int(x, 36) for x in move.split("."))

    def map(self, t, cells):
        """Return the image of a cell group under symmetry t."""
        return self.low[t][cells & 255] | self.high[t][cells >> 8]

    def canonical(self, state, p, obstacle, totals):
        """Return (key, t): the key of the position and the symmetry that makes it canonical."""
        best, best_t = None, 0
        for t in range(8):
            image = (self.map(t, obstacle),) + tuple(self.map(t, x) for x in state)
            if best is None or image < best:
                best, best_t = image, t
        return best + (p,) + tuple(totals), best_t

    def lookup(self, state, p, obstacle, totals):
        """Return the book move (source cell or 0, target cell, size) for this position, or None."""
        if not self.moves:
            return None
        key, t = self.canonical(state, p, obstacle, totals)
        move = self.moves.get(key)
        if move is None:
            return None
        src, dest, size = move
        back = INVERSE[t]
        return (self.map(back, src) if src else 0, self.map(back, dest), size)

    @staticmethod
    def entry(key, move):
        """Return the text of one entry (the inverse of the parsing in __init__)."""
        b36 = lambda n: np.base_repr(int(n), 36).lower()
        return ".".join(map(b36, key)) + ":" + ".".join(map(b36, move))


_BOOK = []


def get_book():
    """Return the book, read only once per process."""
    if not _BOOK:
        _BOOK.append(Book(BOOK))
    return _BOOK[0]


# ------------------------------------------------------------------------------- the agent

def decode_patterns(text):
    """Return the pattern table stored in PATTERNS as an array, or None if there is none."""
    if not text:
        return None
    values = np.frombuffer(base64.b64decode(text), dtype=np.float16).astype(np.float64)
    return values.reshape(PATTERN_KINDS, PATTERN_SIZE)


def decode_net(text):
    """Return the network stored in NET as (W1, b1, w2, b2), or None if there is none."""
    if not text:
        return None
    v = np.frombuffer(base64.b64decode(text), dtype=np.float16).astype(np.float64)
    hidden = (len(v) - 1) // (NET_INPUTS + 2)
    n = NET_INPUTS * hidden
    return v[:n].reshape(NET_INPUTS, hidden), v[n:n + hidden], v[n + hidden:n + 2 * hidden], v[-1]


def encode_net(W1, b1, w2, b2):
    """Return the text for NET (the inverse of decode_net)."""
    flat = np.concatenate([np.ravel(W1), np.ravel(b1), np.ravel(w2), [float(b2)]]).astype(np.float16)
    return base64.b64encode(flat.tobytes()).decode("ascii")


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.board = Board()
        self.evaluator = Evaluator(self.board, WEIGHTS)
        self.evaluator.set_patterns(decode_patterns(PATTERNS))
        self.evaluator.set_net(decode_net(NET))
        self.searcher = Searcher(self.board, self.evaluator)
        self.margin = SAFETY_MARGIN
        self.turns = 0                     # our turns so far, to know how close the 100-ply cap is
        self.book = get_book()
        self.use_book = True
        self.set_style(STYLE)

    def set_style(self, style):
        """Set how the agent plays (see STYLE). The training scripts use it to make weaker or more
        daring opponents; the submitted agent keeps the defaults."""
        self.style = {**STYLE, **style}
        self.searcher.contempt = max(float(self.style["contempt"]), CONTEMPT_FLOOR)
        self.searcher.repetition = bool(self.style["repetition"])
        self.searcher.extensions = bool(self.style["extensions"])
        self.searcher.traps = bool(self.style["traps"])
        self.searcher.practical_play = bool(self.style.get("practical", True))
        self.evaluator.free_lines = float(self.style.get("free_lines", FREE_LINES))
        self.evaluator.cache = ({}, {})
        self.max_depth = int(self.style["max_depth"])
        self.rng = random.Random(int(self.style["seed"]))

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
        state = self.board.load(board, reserves)
        self.searcher.saw(state, player - 1)
        move = None
        if self.use_book:
            move = self.book.lookup(state, player - 1, self.board.obstacle, self.board.totals)
            if move is not None and move not in self.board.moves(state, player - 1, self.board.view(state)):
                move = None                                    # never trust a broken entry
        if move is None:
            move = self.searcher.choose(state, player - 1, self.max_depth)
        if move is None:                                       # every move loses at once
            return get_valid_moves(board, reserves, player)[0]
        if self.style["error_rate"] and self.rng.random() < self.style["error_rate"]:
            move = self.second_choice(state, player - 1, move)
        self.searcher.saw(self.board.play(state, player - 1, move), 2 - player)
        src, dest, size = move
        return Move(self.cell(src) if src else None, self.cell(dest), size)

    def second_choice(self, state, p, best):
        """Return a random one of the 2nd to 4th best moves of a shallow search, if it does not lose
        and is not much worse than the best; otherwise `best`. Makes a deliberately imperfect
        opponent for training. Never used with the default STYLE."""
        searcher = self.searcher
        if abs(searcher.best_score) > WIN_BOUND or searcher.depth_reached == 0:
            return best                                        # a forced win or loss: no games
        searcher.nodes = 0
        now = time.perf_counter()
        if searcher.deadline - now < 60:                       # a real clock: 0.1 s more at most
            searcher.deadline = now + 0.1
        try:
            ranked = searcher.ranked(state, p)
        except OutOfTime:
            return best
        if not ranked:
            return best
        top = ranked[0][0]
        options = [move for score, move in ranked[1:4]
                   if score > -WIN_BOUND and score >= top - self.style["error_margin"]]
        return self.rng.choice(options) if options else best

    @staticmethod
    def cell(bit):
        """Return the (row, column) of a single-bit cell."""
        return divmod(bit.bit_length() - 1, BOARD_SIZE)

    def evaluate(self, board, reserves, player, opponent):
        """Return how good the board is for `player`: higher is better."""
        state = self.board.load(board, reserves)
        return self.evaluator.evaluate(state, player - 1, self.board.view(state))
