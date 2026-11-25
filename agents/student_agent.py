"""Student agent: edit ONLY this file.

Iterative-deepening alpha-beta on a bitmask board.

  * A position is a tuple of six 16-bit masks (S1, M1, L1, S2, M2, L2): one per player and size.
    Bit r * 4 + c is cell (r, c). Reserves follow from the masks, since pieces never leave play.
  * search() is negamax with alpha-beta: every score is seen from the player to move.
  * evaluate_state() scores the positions at the bottom of the search.
"""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

# How much each idea is worth. Every term is (ours - theirs). Terms at 0 are switched off.
WEIGHTS = {
    "line_1": 0.1,           # a line with 1 of our pieces and nothing in the way
    "line_2": 1.0,           # a line two pieces short of winning and nothing in the way
    "visible": 2.0,          # each piece of ours that is on top
    "threat_open": 10.0,     # one piece short of winning, last square empty
    "threat_cover": 5.0,     # one piece short, last square held by a piece we can cover
    "unstoppable": 10.0,     # extra: no free opponent piece can hold that square or break the line
    "fork": 5.0,             # extra: threats on two or more different squares
    "crossing": 0.1,         # a square shared by two of our lines of 2
    "free_large": 0.0,       # a large that can move without giving something away
    "stuck": 0.0,            # penalty for each piece of ours that cannot safely move
    "control": 0.0,          # size of a piece x live lines through its square
    "block": 0.0,            # the same, counting only the lines where it blocks the opponent
}

FULL = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
WIN_SCORE = 1_000_000.0
WIN_BOUND = 900_000.0        # beyond this, a score is a proven win or loss
INFINITY = 10_000_000.0
EXACT, LOWER, UPPER = 0, 1, 2
MAX_TABLE = 400_000          # transposition table entries, to stay far below 500 MB


class OutOfTime(Exception):
    """Raised inside the search when the time for this move is used up."""


class Tables:
    """Lookup tables indexed by a mask of visible pieces. A set of lines is an integer whose bit i
    stands for line i, so "lines where I have 2 and they have 0" is a few integer operations."""

    def __init__(self):
        self.lines = [sum(1 << (r * BOARD_SIZE + c) for r, c in line) for line in LINES[WIN_LENGTH]]
        masks = np.arange(FULL + 1, dtype=np.int64)
        touch = np.zeros(FULL + 1, dtype=np.int64)
        by_count = [np.zeros(FULL + 1, dtype=np.int64) for _ in range(WIN_LENGTH + 1)]
        for i, line in enumerate(self.lines):
            count = np.zeros(FULL + 1, dtype=np.int64)
            for bit in range(BOARD_SIZE * BOARD_SIZE):
                if line >> bit & 1:
                    count += masks >> bit & 1
            touch |= (count > 0).astype(np.int64) << i
            for k in range(WIN_LENGTH + 1):
                by_count[k] |= (count == k).astype(np.int64) << i
        few = np.zeros(FULL + 1, dtype=np.int64)
        for k in range(1, WIN_LENGTH - 2):
            few |= by_count[k]
        self.touch = touch.tolist()                                # lines with at least one piece
        self.few = few.tolist()                                    # 1 piece (more than 2 short)
        self.two_short = by_count[WIN_LENGTH - 2].tolist()
        self.one_short = by_count[WIN_LENGTH - 1].tolist()
        self.full = by_count[WIN_LENGTH].tolist()                  # non-zero means a winning line
        self.all_lines = (1 << len(self.lines)) - 1


_TABLES = []                                                       # built once per process


def get_tables():
    if not _TABLES:
        _TABLES.append(Tables())
    return _TABLES[0]


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.margin = 0.3
        self.max_depth = 40
        self.weights = WEIGHTS
        self.tables = get_tables()
        self.table = ({}, {})              # transposition table, one per player to move
        self.history = {}                  # how often a move caused a cutoff
        self.killers = {}                  # the last cutoff moves at each distance from the root
        self.calls = 0                     # our turns so far, to know how close the 100-ply cap is
        self.obstacle, self.live, self.totals = 0, self.tables.all_lines, (0, 0, 0)
        self.depth_reached, self.nodes = 0, 0
        self.deadline = INFINITY

    # ------------------------------------------------------------------ reading the board

    def load(self, board, reserves):
        """Return the position as six masks, and remember the obstacle and the piece counts."""
        state, obstacle = [0] * 6, 0
        for r, row in enumerate(board.tolist()):
            for c, stack in enumerate(row):
                bit = 1 << (r * BOARD_SIZE + c)
                if stack[0] == OBSTACLE:
                    obstacle = bit
                    continue
                for size in range(NUM_SIZES):
                    if stack[size] != EMPTY:
                        state[3 * (stack[size] - 1) + size] |= bit
        self.obstacle = obstacle
        self.live = self.tables.all_lines & ~self.tables.touch[obstacle]
        self.totals = tuple(int(reserves[1][s]) + state[s].bit_count() for s in range(NUM_SIZES))
        return tuple(state)

    @staticmethod
    def views(state, p):
        """Return what player p (0 or 1) and the opponent show:
        (visible S, M, L and all of p; the same for the opponent; p's top pieces that cover an
        opponent piece; p's top pieces that cover a piece of p; those two for the opponent)."""
        if p == 0:
            s1, m1, l1, s2, m2, l2 = state
        else:
            s2, m2, l2, s1, m1, l1 = state
        larges = l1 | l2
        mediums = m1 | m2
        not_l, not_ml = ~larges, ~(larges | mediums)
        vm1, vm2, vs1, vs2 = m1 & not_l, m2 & not_l, s1 & not_ml, s2 & not_ml
        # What lies directly under each top piece: a medium if there is one, else a small.
        u1 = m1 | (s1 & ~mediums)
        u2 = m2 | (s2 & ~mediums)
        return (vs1, vm1, l1, vs1 | vm1 | l1, vs2, vm2, l2, vs2 | vm2 | l2,
                (l1 & u2) | (vm1 & s2), (l1 & u1) | (vm1 & s1),
                (l2 & u1) | (vm2 & s1), (l2 & u2) | (vm2 & s2))

    # ------------------------------------------------------------------ threats

    def hard_pins(self, opp_top, covers_opp):
        """Return [(cell, line)]: our pieces that complete an opponent line when they leave `line`."""
        pins = []
        short = self.tables.one_short[opp_top] & self.live
        while short:
            low = short & -short
            short ^= low
            line = self.tables.lines[low.bit_length() - 1]
            cell = line & ~opp_top
            if cell & covers_opp:
                pins.append((cell, line))
        return pins

    @staticmethod
    def best_finisher(line, target, vis, hand, opp_vis, covers_own, pins):
        """Return the largest size that can fill `target`, the last cell of `line`, this turn; -1 if
        none. A board piece counts if it is not needed in the line (or leaves one of our own pieces
        behind), and lifting it does not reveal a complete opponent line."""
        need = 2 if target & opp_vis[2] else 1 if target & opp_vis[1] else 0 if target & opp_vis[0] else -1
        for size in (LARGE, MEDIUM, SMALL):
            if size <= need:
                return -1
            if hand[size]:
                return size
            if ALLOW_MOVES:
                pieces = vis[size] & (~line | covers_own)
                for cell, pin_line in pins:
                    if not target & pin_line:
                        pieces &= ~cell
                if pieces:
                    return size
        return -1

    def in_hand(self, state, p):
        totals, base = self.totals, 3 * p
        return (totals[0] - state[base].bit_count(), totals[1] - state[base + 1].bit_count(),
                totals[2] - state[base + 2].bit_count())

    def can_win(self, state, p, view):
        """Return True if p, to move, has a winning move."""
        top = view[3]
        short = self.tables.one_short[top] & self.live
        if not short:
            return False
        pins = self.hard_pins(view[7], view[8])
        hand = self.in_hand(state, p)
        while short:
            low = short & -short
            short ^= low
            line = self.tables.lines[low.bit_length() - 1]
            if self.best_finisher(line, line & ~top, view[0:3], hand, view[4:7], view[9], pins) >= 0:
                return True
        return False

    # ------------------------------------------------------------------ evaluation

    def stuck_cells(self, vis, top, hand, opp_vis, opp_top, opp_hand, covers_opp, state, p):
        """Return the mask of our top pieces that cannot safely leave: lifting one would complete an
        opponent line, uncover a line the opponent could finish, or stop blocking such a line."""
        if not ALLOW_MOVES:
            return 0
        tables, stuck = self.tables, 0

        def can_fill(line, need):
            for size in range(need + 1, NUM_SIZES):
                if opp_hand[size] or opp_vis[size] & ~line:
                    return True
            return False

        def top_size(cell):
            for size in (LARGE, MEDIUM, SMALL):
                if cell & (vis[size] | opp_vis[size]):
                    return size
            return -1

        short = tables.one_short[opp_top] & self.live
        while short:
            low = short & -short
            short ^= low
            line = tables.lines[low.bit_length() - 1]
            cell = line & ~opp_top
            if not cell & top:
                continue
            if cell & covers_opp:
                stuck |= cell                                      # reveals a complete line
            else:                                                  # we are the last blocker
                base = 3 * p
                size = top_size(cell)
                under = 1 if size == 2 and cell & state[base + 1] else 0 if size > 0 and cell & state[base] else -1
                if can_fill(line, under):
                    stuck |= cell
        short = tables.two_short[opp_top] & self.live
        while short:
            low = short & -short
            short ^= low
            line = tables.lines[low.bit_length() - 1]
            rest = line & ~opp_top
            cells = rest & covers_opp
            while cells:
                cell = cells & -cells
                cells ^= cell
                if can_fill(line, top_size(rest ^ cell)):
                    stuck |= cell
        return stuck

    def score_side(self, state, p, view):
        """Return the score of player p. `view` is views(state, p)."""
        w, t, lines = self.weights, self.tables, self.tables.lines
        vis, top, opp_vis, opp_top = view[0:3], view[3], view[4:7], view[7]
        score = w["visible"] * top.bit_count()

        clear = self.live & ~t.touch[opp_top]                      # lines without opponent pieces
        score += w["line_1"] * (t.few[top] & clear).bit_count()
        twos = t.two_short[top] & clear
        if twos:
            n = twos.bit_count()
            score += w["line_2"] * n
            if n > 1 and w["crossing"]:
                union, cells = 0, 0
                while twos:
                    low = twos & -twos
                    twos ^= low
                    rest = lines[low.bit_length() - 1] & ~top
                    union |= rest
                    cells += rest.bit_count()
                score += w["crossing"] * (cells - union.bit_count())

        short = t.one_short[top] & self.live
        opp_stuck = None
        if short:
            hand, targets = self.in_hand(state, p), 0
            pins = self.hard_pins(opp_top, view[8])
            while short:
                low = short & -short
                short ^= low
                line = lines[low.bit_length() - 1]
                target = line & ~top
                best = self.best_finisher(line, target, vis, hand, opp_vis, view[9], pins)
                if best < 0:
                    continue
                targets |= target
                score += w["threat_cover"] if target & opp_top else w["threat_open"]
                if opp_stuck is None:
                    opp_hand = self.in_hand(state, 1 - p)
                    opp_stuck = self.stuck_cells(opp_vis, opp_top, opp_hand, vis, top, hand, view[10], state, 1 - p)
                    free = -1                                      # largest piece the opponent can use
                    for size in (LARGE, MEDIUM, SMALL):
                        if opp_hand[size] or (ALLOW_MOVES and opp_vis[size] & ~opp_stuck):
                            free = size
                            break
                need = 1 if target & opp_vis[1] else 0 if target & opp_vis[0] else -1
                weakest = 0 if line & vis[0] else 1 if line & vis[1] else 2
                held = free > need and free >= best
                if not held and free <= weakest:
                    score += w["unstoppable"]
            if targets & (targets - 1):
                score += w["fork"]

        if w["free_large"] or w["stuck"]:
            hand, opp_hand = self.in_hand(state, p), self.in_hand(state, 1 - p)
            stuck = self.stuck_cells(vis, top, hand, opp_vis, opp_top, opp_hand, view[8], state, p)
            larges = hand[2] + ((vis[2] & ~stuck).bit_count() if ALLOW_MOVES else 0)
            score += w["free_large"] * larges - w["stuck"] * stuck.bit_count()
        if w["control"] or w["block"]:
            blocked = t.touch[opp_top] & self.live
            for size in (MEDIUM, LARGE):
                cells = vis[size]
                while cells:
                    cell = cells & -cells
                    cells ^= cell
                    through = t.touch[cell]
                    score += size * (w["control"] * (through & self.live).bit_count()
                                     + w["block"] * (through & blocked).bit_count())
        return score

    def evaluate_state(self, state, p, view):
        """Return how good the position is for p."""
        mine = self.score_side(state, p, view)
        flipped = view[4:8] + view[0:4] + view[10:12] + view[8:10]
        return mine - self.score_side(state, 1 - p, flipped)

    def evaluate(self, board, reserves, player, opponent):
        """Return how good the board is for `player`: higher is better, and swapping the players
        flips the sign. The search uses evaluate_state directly."""
        state = self.load(board, reserves)
        return self.evaluate_state(state, player - 1, self.views(state, player - 1))

    # ------------------------------------------------------------------ moves

    def generate(self, state, p, view, ply, table_move):
        """Return the moves of p as (order, code, src, dest, size), best guesses first.

        Moves that reveal a complete opponent line lose at once, so they are left out."""
        t, live = self.tables, self.live
        vis, top, opp_top = view[0:3], view[3], view[7]
        empty = FULL & ~(top | opp_top | self.obstacle)
        ok = (empty, empty | view[0] | view[4], empty | view[0] | view[4] | view[1] | view[5])
        pins = self.hard_pins(opp_top, view[8])

        # Squares that matter: in an opponent line one short, then in any clear line two short.
        hot, warm = 0, 0
        lines = t.one_short[opp_top] & live
        while lines:
            low = lines & -lines
            lines ^= low
            hot |= t.lines[low.bit_length() - 1]
        lines = ((t.two_short[top] & ~t.touch[opp_top]) | (t.two_short[opp_top] & ~t.touch[top])
                 | (t.one_short[top])) & live
        while lines:
            low = lines & -lines
            lines ^= low
            warm |= t.lines[low.bit_length() - 1]

        history, killers = self.history, self.killers.get(ply, ())
        hand = self.in_hand(state, p)
        moves = []
        for size in (LARGE, MEDIUM, SMALL):
            sources = [0] if hand[size] else []
            if ALLOW_MOVES:
                pieces = vis[size]
                while pieces:
                    src = pieces & -pieces
                    pieces ^= src
                    sources.append(src)
            for src in sources:
                dests = ok[size] & ~src
                for cell, pin_line in pins:
                    if src == cell:
                        dests &= pin_line
                while dests:
                    dest = dests & -dests
                    dests ^= dest
                    code = src << 18 | dest << 2 | size
                    if code == table_move:
                        order = 1e9
                    elif code in killers:
                        order = 1e8
                    else:
                        order = history.get(code, 0)
                        if dest & hot:
                            order += 4000
                        if dest & warm:
                            order += 1000
                        if dest & opp_top:
                            order += 1500
                        if src & (hot | warm):
                            order -= 700                           # leaves a useful square
                    moves.append((order, code, src, dest, size))
        moves.sort(reverse=True)
        return moves

    @staticmethod
    def play(state, p, src, dest, size):
        i = 3 * p + size
        mask = (state[i] & ~src) | dest
        return state[:i] + (mask,) + state[i + 1:]

    # ------------------------------------------------------------------ search

    def search(self, state, p, depth, alpha, beta, ply):
        """Return the value of the position for p, to move, searched `depth` plies deep.

        alpha: the score we are already sure of. beta: what the opponent already has elsewhere;
        once a move reaches it, the opponent will not allow this position, so we stop (cutoff)."""
        self.nodes += 1
        if time.perf_counter() >= self.deadline:
            raise OutOfTime
        if self.game_ply + ply >= MAX_PLIES:
            return 0.0                                             # draw by the ply cap
        view = self.views(state, p)
        if self.can_win(state, p, view):
            return WIN_SCORE - ply - 1                             # sooner wins score higher
        if depth <= 0:
            return self.evaluate_state(state, p, view)

        table, table_move, alpha_before = self.table[p], 0, alpha
        entry = table.get(state)
        if entry is not None:
            e_depth, e_flag, e_score, table_move = entry
            if e_depth == depth or (e_depth > depth and not self.near_cap):
                if e_score > WIN_BOUND:                            # stored from this position
                    e_score -= ply
                elif e_score < -WIN_BOUND:
                    e_score += ply
                if e_flag == EXACT or (e_flag == LOWER and e_score >= beta) or (e_flag == UPPER and e_score <= alpha):
                    return e_score

        moves = self.generate(state, p, view, ply, table_move)
        if not moves:
            if ALLOW_MOVES:                                        # only losing or no moves
                return -(WIN_SCORE - ply - 1)
            other = self.views(state, 1 - p)
            if not self.generate(state, 1 - p, other, ply, 0):
                return 0.0                                         # nobody can place: draw
            return -self.search(state, 1 - p, depth - 1, -beta, -alpha, ply + 1)

        best, best_code, first = -INFINITY, 0, True
        for order, code, src, dest, size in moves:
            child = self.play(state, p, src, dest, size)
            if first:
                score = -self.search(child, 1 - p, depth - 1, -beta, -alpha, ply + 1)
                first = False
            else:                                                  # expect it to be worse: cheap test
                score = -self.search(child, 1 - p, depth - 1, -alpha - 0.001, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.search(child, 1 - p, depth - 1, -beta, -alpha, ply + 1)
            if score > best:
                best, best_code = score, code
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        self.history[code] = self.history.get(code, 0) + depth * depth
                        self.killers[ply] = (code,) + self.killers.get(ply, ())[:1]
                        break

        flag = UPPER if best <= alpha_before else LOWER if best >= beta else EXACT
        stored = best + ply if best > WIN_BOUND else best - ply if best < -WIN_BOUND else best
        if len(table) >= MAX_TABLE // 2:
            table.clear()
        table[state] = (depth, flag, stored, best_code)
        return best

    def choose(self, state, p):
        """Return the best move as (src, dest, size), searching depth 1, 2, 3, ... until time is up."""
        view = self.views(state, p)
        moves = self.generate(state, p, view, 0, 0)
        if not moves:
            return None
        for _, _, src, dest, size in moves:                        # win now
            child = self.views(self.play(state, p, src, dest, size), p)
            if self.tables.full[child[3]]:
                self.depth_reached = 1
                return src, dest, size

        best = moves[0]
        plies_left = MAX_PLIES - self.game_ply
        try:
            for depth in range(1, min(self.max_depth, plies_left) + 1):
                if depth == plies_left:                            # scores now depend on the cap
                    self.near_cap = True
                    self.table[0].clear()
                    self.table[1].clear()
                alpha, scored, iteration_best = -INFINITY, [], None
                for move in moves:
                    child = self.play(state, p, *move[2:])
                    if iteration_best is None:
                        score = -self.search(child, 1 - p, depth - 1, -INFINITY, -alpha, 1)
                    else:
                        score = -self.search(child, 1 - p, depth - 1, -alpha - 0.001, -alpha, 1)
                        if score > alpha:
                            score = -self.search(child, 1 - p, depth - 1, -INFINITY, -alpha, 1)
                    scored.append((score, move))
                    if score > alpha:
                        alpha, iteration_best = score, move
                        # The previous best is always searched first, so a better move found
                        # before time runs out can be trusted.
                        best = move
                self.depth_reached = depth
                self.best_score = alpha
                # Best move first next time, then the old order.
                moves = [best] + [m for m in moves if m is not best]
                if abs(alpha) > WIN_BOUND:
                    break                                          # proven win or loss
        except OutOfTime:
            pass
        return best[2:]

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        self.deadline = start + STEP_TIME_LIMIT - self.margin
        self.game_ply = min(2 * self.calls + player - 1, MAX_PLIES - 1)
        self.calls += 1
        self.near_cap = self.game_ply + 20 >= MAX_PLIES
        self.nodes, self.depth_reached, self.best_score = 0, 0, 0.0
        self.killers = {}
        self.history = {code: n // 4 for code, n in self.history.items() if n >= 4}
        if self.near_cap:
            self.table[0].clear()
            self.table[1].clear()

        state = self.load(board, reserves)
        choice = self.choose(state, player - 1)
        if choice is None:                                         # every move loses at once
            return get_valid_moves(board, reserves, player)[0]
        src, dest, size = choice
        cell = lambda bit: divmod(bit.bit_length() - 1, BOARD_SIZE)
        return Move(cell(src) if src else None, cell(dest), size)
