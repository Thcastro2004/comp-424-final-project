"""Add the opening book to an agent file (after patches/draw_aware.py).

  env/bin/python training/patches/book.py SRC DST [BOOKFILE]

BOOKFILE: a text file with the book entries (training/book.py writes it); without it BOOK is empty.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
book = open(sys.argv[3]).read().strip() if len(sys.argv) > 3 else ""
text = open(src, encoding="utf-8").read()


def sub(old, new):
    global text
    if old not in text:
        sys.exit(f"snippet not found:\n{old}")
    text = text.replace(old, new, 1)


sub('''# --- MODEL END
''', f'''# --- MODEL END

# The opening book (training/book.py): positions up to symmetry -> the move to play. Each entry is
# "key:move" with base-36 numbers; see Book.
BOOK = {book!r}
''')

sub('''# ------------------------------------------------------------------------------- the agent
''', '''# ------------------------------------------------------------------------------- opening book

INVERSE = (0, 3, 2, 1, 4, 5, 6, 7)    # symmetry INVERSE[t] undoes symmetry t (see Book.symmetry)


class Book:
    """The opening book: the move to play in a position, prepared offline (training/book.py).

    A rotated or mirrored position is the same position, so every position is stored once, in its
    canonical form: of its 8 images under the symmetries, the smallest (obstacle, state) tuple.
    Its key also holds the player to move and the piece totals (which size was removed). To use
    an entry, the stored move is mapped back by the inverse of the symmetry that made the position
    canonical. A cell group is mapped one byte at a time (two lookups)."""

    def __init__(self, text):
        self.low, self.high = [], []
        for t in range(8):
            lo, hi = [0] * 256, [0] * 256
            for i in range(16):
                r, c = self.symmetry(t, i // 4, i % 4)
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

    @staticmethod
    def symmetry(t, r, c):
        """Return where symmetry t (0-7) of the square takes cell (r, c): 0-3 rotate by 0, 90,
        180, 270 degrees; 4-7 mirror (left-right, up-down, and the two diagonals)."""
        return ((r, c), (c, 3 - r), (3 - r, 3 - c), (3 - c, r),
                (r, 3 - c), (3 - r, c), (c, r), (3 - c, 3 - r))[t]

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
''')

sub('''        self.turns = 0                     # our turns so far, to know how close the 100-ply cap is
''', '''        self.turns = 0                     # our turns so far, to know how close the 100-ply cap is
        self.book = get_book()
        self.use_book = True
''')

sub('''        self.searcher.saw(state, player - 1)
        move = self.searcher.choose(state, player - 1, self.max_depth)
''', '''        self.searcher.saw(state, player - 1)
        move = None
        if self.use_book:
            move = self.book.lookup(state, player - 1, self.board.obstacle, self.board.totals)
            if move is not None and move not in self.board.moves(state, player - 1, self.board.view(state)):
                move = None                                    # never trust a broken entry
        if move is None:
            move = self.searcher.choose(state, player - 1, self.max_depth)
''')

open(dst, "w", encoding="utf-8").write(text)
print(f"wrote {dst} ({len(text.encode()) / 1e6:.3f} MB)")
