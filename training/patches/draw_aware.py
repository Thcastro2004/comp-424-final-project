"""Apply the draw-aware search changes to an agent file (core_agent.py or student_agent.py).

  env/bin/python training/patches/draw_aware.py SRC DST

Idempotent replacements of exact snippets: fails loudly if a snippet is not found.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()


def sub(old, new):
    global text
    if old not in text:
        sys.exit(f"snippet not found:\n{old}")
    text = text.replace(old, new, 1)


# ---- constants
sub('''TRAP_GAIN = 0.1              # a trap move must make this much more of the replies lose than the best
''', '''TRAP_GAIN = 0.1              # a trap move must make this much more of the replies lose than the best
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
''')

# ---- searcher state
sub('''        self.ext_limit = 0                     # no extension at or beyond this distance from the root
''', '''        self.ext_limit = 0                     # no extension at or beyond this distance from the root
        self.practical_play = True             # choose among sound moves the one hardest to answer
        self.scores = []                       # the search score of each of our turns, for stalls
        self.vcf_memo = {}
''')

sub('''        self.history = {move: n // 4 for move, n in self.history.items() if n >= 4}
''', '''        self.history = {move: n // 4 for move, n in self.history.items() if n >= 4}
        self.vcf_memo = {}
''')

# ---- choose: root forcing win, practical selection
sub('''        except OutOfTime:
            pass                                               # best_move is still valid
        self.deadline = deadline
        if self.traps and abs(self.best_score) < WIN_BOUND and self.depth_reached >= 3:
            self.best_move = self.trappiest(state, p, self.best_move)
        return self.best_move
''', '''        except OutOfTime:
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
''')

# ---- free lines: the fortress term of the evaluation
sub('''ROOT_VCF = 5                 # the same, when looking for our own forced win at the root
''', '''ROOT_VCF = 5                 # the same, when looking for our own forced win at the root
FREE_LINES = 0.0             # each open line without an opponent large, ours minus theirs (Evaluator.score)
''')

sub('''        self.weights = weights

    @property''', '''        self.free_lines = FREE_LINES
        self.weights = weights

    @property''')

sub('''        if self.patterns is not None:
            score += self.pattern_score(view, p)
        if self.net is not None:
            score += self.net.score(state, p, board)
        return score
''', '''        if self.free_lines:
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
''')

# ---- style flag
sub('''        self.searcher.traps = bool(self.style["traps"])
''', '''        self.searcher.traps = bool(self.style["traps"])
        self.searcher.practical_play = bool(self.style.get("practical", True))
        self.evaluator.free_lines = float(self.style.get("free_lines", FREE_LINES))
        self.evaluator.cache = ({}, {})
''')

open(dst, "w", encoding="utf-8").write(text)
print(f"wrote {dst}")
