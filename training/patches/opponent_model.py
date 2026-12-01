"""Opponent model: risky (practical / trap) moves only against opponents shown to miss best replies (Nov 30).

  env/bin/python training/patches/opponent_model.py SRC DST      (after patches/book.py and patches/timing.py)

Every time we search, our predicted reply is the opponent's best move in the position we leave
(free: the transposition table already holds it). On our next turn we see what it actually played.
A reply counts only when the opponent had a real choice (we did not threaten to win, and it had at
least 2 replies that do not lose at once). Exact matches turned out to say little (strong agents
pick an equally good other move most of the time, 30-39% matches), so the measure is the score:
our search score after its reply minus the score we expected after its best reply (our previous
root score). A rise of MISTAKE_GAIN or more is a mistake; WEAK_AFTER mistakes make it weak.

Policy, every turn:
  * before DECIDE_PLY, or while the opponent has made fewer than WEAK_AFTER mistakes or they are
    under WEAK_RATE of our searched turns: play carefully. The best move of the search, no practical choice, no trap
    search, and the time those took (TRAP_SHARE) goes to the main search instead: a deeper search.
  * otherwise (the opponent has missed enough of the best replies): practical play and traps, as
    before this patch.
It keeps measuring all game long, so the decision can change both ways.

Also: the search stops at 1.85 s (SAFETY_MARGIN 0.15) and no node starts after 1.90 s
(HARD_MARGIN 0.10), down from 1.9 / 1.95 s: the Nov 30 test had 1 strike in 35k moves at 1.9 s.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()


def sub(old, new):
    global text
    if old not in text:
        sys.exit(f"snippet not found:\n{old}")
    text = text.replace(old, new, 1)


sub("SAFETY_MARGIN = 0.1          # seconds of the time limit we do not use: the search stops at 1.9 s\n"
    "HARD_MARGIN = 0.05           # no search node starts later than 1.95 s after step() began\n",
    "SAFETY_MARGIN = 0.15         # seconds of the time limit we do not use: the search stops at 1.85 s\n"
    "HARD_MARGIN = 0.10           # no search node starts later than 1.90 s after step() began\n")

sub("FREE_LINES = 0.0 ", """DECIDE_PLY = 28              # no practical or trap moves before this ply: first learn the opponent
MISTAKE_GAIN = 1.5           # a reply that leaves our search score this much above what we expected is a mistake
WEAK_AFTER = 3               # mistakes after which the opponent is weak (falls for practical / trap moves) ...
WEAK_RATE = 0.2              # ... if they are also at least this share of our searched turns so far
FREE_LINES = 0.0 """)

# choose(): remember the score of every searched turn (stalled() needs them even in careful turns)
sub('''        self.deadline = deadline
        if self.practical_play and abs(self.best_score) < WIN_BOUND:
            self.scores.append(self.best_score)
''', '''        self.deadline = deadline
        if abs(self.best_score) < WIN_BOUND:
            self.scores.append(self.best_score)
        if self.practical_play and abs(self.best_score) < WIN_BOUND:
''')

sub('''        self.book = get_book()
        self.use_book = True
''', '''        self.book = get_book()
        self.use_book = True
        self.predicted = None              # (state we left, opponent to move, our predicted reply)
        self.observed, self.hits = 0, 0    # counted opponent replies, and how many were the predicted one
        self.counted = False               # the opponent's last reply was a real choice
        self.expected = None               # our search score after our last move (the opponent's best reply)
        self.gains = []                    # per counted reply: how much better it left us than its best reply
        self.searched_turns = 0            # our turns decided by a search (not the book)
''')

sub('''        state = self.board.load(board, reserves)
        self.searcher.saw(state, player - 1)
        move = None
''', '''        state = self.board.load(board, reserves)
        self.searcher.saw(state, player - 1)
        self.observe(state)
        risky = game_ply >= DECIDE_PLY and not self.opponent_strong()
        self.searcher.practical_play = risky and bool(self.style.get("practical", True))
        self.searcher.traps = risky and bool(self.style["traps"])
        move = None
''')

sub('''        self.searcher.saw(self.board.play(state, player - 1, move), 2 - player)
        src, dest, size = move
''', '''        left = self.board.play(state, player - 1, move)
        self.searcher.saw(left, 2 - player)
        entry = self.searcher.table[2 - player].get(left)          # filled by this turn's search
        self.predicted = (left, 2 - player, entry[3]) if entry is not None and entry[3] is not None else None
        src, dest, size = move
''')

sub('''    def second_choice(self, state, p, best):''', '''    def observe(self, state):
        """Compare the opponent's last move with the reply our search predicted, if it had a real choice."""
        self.counted = False
        if self.predicted is None:
            return
        left, q, predicted = self.predicted
        self.predicted = None
        board = self.board
        view = board.view(left)
        if board.threats(left, 1 - q, view):                      # it had to block our win
            return
        actual, safe = None, 0
        for reply in board.moves(left, q, view):
            after = board.play(left, q, reply)
            if after == state:
                actual = reply
            if not board.threats(after, 1 - q, board.view(after)):
                safe += 1
        if actual is None or safe < 2:
            return
        self.observed += 1
        self.hits += actual == predicted
        self.counted = True

    def opponent_strong(self):
        """True until the opponent has made WEAK_AFTER mistakes (replies after which our search
        score rose by at least MISTAKE_GAIN over the score we expected after its best reply) and
        those make up at least WEAK_RATE of our searched turns. A count alone builds up from search
        noise and evaluation disagreements over a long drawn game: on the Nov 30 real-clock games it
        flagged spsa1 in 61% of games (from ply 56 on). With the rate: shallow 54%, sloppy 52%,
        v1 45%, spsa1 10%, spsa2 7%, grad 9%, nn agents 1%."""
        mistakes = sum(gain >= MISTAKE_GAIN for gain in self.gains)
        return mistakes < WEAK_AFTER or mistakes < WEAK_RATE * self.searched_turns

    def second_choice(self, state, p, best):''')

sub('''        if move is None:
            move = self.searcher.choose(state, player - 1, self.max_depth)
''', '''        from_search = move is None
        if move is None:
            move = self.searcher.choose(state, player - 1, self.max_depth)
''')

sub('''        if self.style["error_rate"] and self.rng.random() < self.style["error_rate"]:''', '''        searched = from_search and self.searcher.depth_reached > 0 and abs(self.searcher.best_score) < WIN_BOUND
        if searched and self.counted and self.expected is not None:
            self.gains.append(self.searcher.best_score - self.expected)
        if from_search and self.searcher.depth_reached > 0:
            self.searched_turns += 1
        self.expected = self.searcher.best_score if searched else None
        if self.style["error_rate"] and self.rng.random() < self.style["error_rate"]:''')

open(dst, "w", encoding="utf-8").write(text)
print(f"wrote {dst}")
