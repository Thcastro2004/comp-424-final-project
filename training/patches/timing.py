"""Use more of the 2 s clock: stop searching at 1.9 s, never run past 1.95 s (Nov 30).

  env/bin/python training/patches/timing.py SRC DST

Before: SAFETY_MARGIN = 0.3, so every phase (main search, forcing wins, practical/trap choice)
worked to a deadline 1.7 s after step() started.
After:  SAFETY_MARGIN = 0.1 (the soft stop, 1.9 s) and HARD_MARGIN = 0.05 (the hard stop, 1.95 s).
Every deadline a phase sets is clamped to the hard stop, including the 0.1 s extension in
second_choice, so no search node can start after 1.95 s. With a node budget (training tools set
margin to -1e9) the hard stop moves out with the deadline, so node-limited games are unchanged.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()


def sub(old, new):
    global text
    if old not in text:
        sys.exit(f"snippet not found:\n{old}")
    text = text.replace(old, new, 1)


sub("SAFETY_MARGIN = 0.3          # seconds of the time limit we do not use\n",
    "SAFETY_MARGIN = 0.1          # seconds of the time limit we do not use: the search stops at 1.9 s\n"
    "HARD_MARGIN = 0.05           # no search node starts later than 1.95 s after step() began\n")

sub('''    def start_turn(self, game_ply, deadline):
        """Prepare for a new turn. game_ply: how many turns the game has had so far."""
        self.game_ply, self.deadline = game_ply, deadline
''', '''    def start_turn(self, game_ply, deadline, hard=None):
        """Prepare for a new turn. game_ply: how many turns the game has had so far. deadline: when
        to stop searching; hard: the time no phase may run past (at least the deadline)."""
        self.hard = max(deadline, hard if hard is not None else deadline)
        self.game_ply, self.deadline = game_ply, deadline
''')

sub('''        deadline = time.perf_counter() + STEP_TIME_LIMIT - self.margin
        game_ply = min(2 * self.turns + player - 1, MAX_PLIES - 1)
        self.turns += 1
        self.searcher.start_turn(game_ply, deadline)
''', '''        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - self.margin
        hard = start + STEP_TIME_LIMIT - HARD_MARGIN
        game_ply = min(2 * self.turns + player - 1, MAX_PLIES - 1)
        self.turns += 1
        self.searcher.start_turn(game_ply, min(deadline, hard) if deadline < start + 60 else deadline, hard)
''')

sub('''            searcher.deadline = now + 0.1
''', '''            searcher.deadline = min(now + 0.1, searcher.hard)
''')

open(dst, "w", encoding="utf-8").write(text)
print(f"wrote {dst}")
