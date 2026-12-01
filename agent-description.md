# Student agent: summary (Dec 1 submission)

**What it is:** one file (`agents/student_agent.py`, 424 KB, numpy + stdlib only), with all learned values embedded as constants. → [details](#t2-engine)
- **Board:** six 16-bit bitboards (one per player and piece size), plus precomputed tables of the winning lines through each cell, so generating moves and checking for wins and threats is fast. → [board](#t2-board)
- **Search:** negamax alpha-beta with:
  - iterative deepening, principal variation search (PVS) and late move reductions
  - a transposition table capped at 400k entries
  - history move ordering
  - threat extensions
  - repetition scored as a draw, with a contempt of at least 1.0

  It runs about 270k nodes per move and reaches depth 5-6 in the opening and middlegame, 7-9 late in the game, and up to 40 in closed endgames. → [search](#t2-search), [depth data](#t9-depth)
- **Time:** the search stops at 1.85 s and starts no new node after 1.90 s, inside the 2 s limit. Peak memory is about 300 MB, under the 500 MB cap. → [time management](#t7-time)
- **Evaluation:** 16 hand-designed features, each counted as ours minus theirs (threats, near-complete lines, line control, gobbled pieces, reserves, tempo, …), plus a small neural network correction (136 inputs → 32 ReLU units → 1). → [evaluation and weights](#t3-evaluation)

**How it was trained (from scratch, self-built training ground, 20k nodes per move):** → [training ground](#t4-training)
1. **v1:** 4 hand-set weights, used as the 1000-Elo anchor.
2. **Core agent:** 12 new features added at weight 0, so it starts out playing exactly like v1.
3. **SPSA tuning:** 15 weights tuned over 31,500 game pairs against itself and a league of styled bots: deeper v1, aggressive, defensive, sloppy, blunder, shallow, greedy and random. → [SPSA](#t4-spsa)
4. **Network:** fitted with numpy and Adam on 545k self-play positions. Each target is 75% the search score and 25% the game result. → [network](#t4-nn)
5. **Selection:** a real-clock tournament among the top 5 of each method. `nn-spsa-0072` won narrowly (1104 Elo against v1 = 1000). → [selection](#t4-selection)

**Strategy on top of the search:**
- **Opening book:** 10,918 positions, merged across board symmetries. Each was searched for 4 s, and the candidate moves at the root and at the most-reached ply-1 positions were also played out against the test agents. → [book](#t5-book)
- **Draw-aware practical play:** may pick a near-best move that is harder to answer, judged by how often a shallow opponent's likely replies lose to a forced win, including chains of threats. → [fortresses and practical play](#t5-draws)
- **Opponent model:**
  - Plays only the best move until ply 28 and against opponents it judges strong.
  - Switches to practical and trap moves only after at least 3 opponent replies that each left our score 1.5 or more above what we expected, and only if those make up at least 20% of our searched turns.

  → [opponent model](#t6-opponent)

**What we tried that didn't help:** → [full list](#t10-negative)
- an evaluation term for fortresses (three larges blocking every line), which made the agent weaker
- top-N pruning of opponent moves, rejected because the branching factor is about 4, so one extra ply costs about 4× the work
- an exact-match predictor of the opponent's move: even strong agents match only 30-39% of the time
- a count-only weak-opponent rule, which misjudged the strong SPSA agents as weak
- the Nov 30 book update alone, which made no measurable difference

**Final tests (Nov 30, official referee, real 2 s clock, sandboxed, same 48 setups for every version):** → [method](#t8-method), [full tables](#t9-results)
- **Against 9 agents (900 games):** 248-647-5 (score 0.635).
  - Greedy 100%, shallow 0.875, sloppy 0.67, v1 0.665.
  - All five trained agents are about 0.5, almost all draws.
- **Bots imitating classmates (400 games):** 215-185-0 (0.769), +0.014 over the previous submission on the same games.
- **Head-to-head against the previous submission:** 4-194-2 over 200 games, so the two versions are equally strong.
- **Final detector check (300 games):** 0 losses.
- **Official grading command (against random, `--strict`):** 100-0-0.
- **Safety:** 1,840 games at the final 1.85 s limit, 0 strikes, 0 forfeits, maximum move 1.96 s, peak memory 301 MB.

---

# Technical details

Contents:
1. [Development timeline](#t1-timeline)
2. [Engine](#t2-engine)
3. [Evaluation](#t3-evaluation)
4. [Training ground](#t4-training)
5. [Fortresses, practical play, opening book](#t5-draws)
6. [Opponent model](#t6-opponent)
7. [Time management](#t7-time)
8. [Test method](#t8-method)
9. [Results](#t9-results)
10. [Negative results](#t10-negative)
11. [Files](#t11-files)

<a id="t1-timeline"></a>
## 1. Development timeline

| Date | Version (frozen copy in `training/versions/`) | Change | Measured effect |
|---|---|---|---|
| Nov 27 | `v1.py` | Hand-set 4-feature eval, plain alpha-beta | Anchor, 1000 Elo |
| Nov 27 | `core0.py` | v1 + 12 new features at weight 0, style settings | Identical node counts and mirrored games to v1 (verified) |
| Nov 27 | `core1.py` | Speed work: eval cache, one-pass evaluation | 1.31× faster with a trained model |
| Nov 27 | `core2-lmr.py` | Late move reductions | 47% fewer nodes to depth 5, +16.5 Elo [+0.8, +32.3] (400 games, equal nodes) |
| Nov 27–28 | `ground.db` | Training ground ran for about 26 h: SPSA, gradient, nn-spsa, nn-grad, evolve, arena, realtime | 111,248 training games, 337 agents rated |
| Nov 28 | `student-before-nn-spsa.py` → `core3-before-draws.py` | Selected `nn-spsa-0072`, then added repetition = draw, threat extensions, trap tiebreak | Nov 28 checkpoint: 0 losses to weaker baselines, 1 loss in 48 to trained agents |
| Nov 29 | `draw-aware.py`, `final.py` | Draw-aware practical move choice, danger scaling, opening book with trials | 0.674 vs 0.643 at the real clock (+0.031) |
| Nov 30 | `opponent-model.py` | Nov 30 book, 1.85 s / 1.90 s clock, opponent model (count rule) | +0.011 ± 0.010 vs no opponent model, 900 paired games |
| Nov 30 | `opponent-model-rate.py` = **submission** | Detector needs a 20% rate, not only 3 mistakes | spsa losses gone, 0 losses in 300 games |

Each change after Nov 28 is a scripted edit in `training/patches/` (`draw_aware.py`, `book.py`, `timing.py`, `opponent_model.py`). The same edit is applied to the training agent and to the submission, and the script fails if its target code is not found.

<a id="t2-engine"></a>
## 2. Engine

<a id="t2-board"></a>
### 2.1 Board representation
- **Board:** 4×4 = 16 cells, so each bitboard is a 16-bit integer.
- **Position:** 6 bitboards, one per (player, size). A bit is set whenever that piece is on the cell, visible or covered. Visibility is computed with masks: a small is visible unless a medium or large covers its cell.
- **Precomputed tables:**
  - `_LINES`: the 10 winning lines (4 rows, 4 columns, 2 diagonals) as masks
  - `_SPREAD`: for any cell group, the lines through it
  - byte lookup tables, so per-cell queries become two table reads
- **Wins and threats:** a line of 4 visible pieces of one colour, with the obstacle cell never usable. "Threats" are lines one move from a win, used for win and loss checks, extensions and the evaluation.

<a id="t2-search"></a>
### 2.2 Search
| Element | Setting |
|---|---|
| Algorithm | Negamax alpha-beta, principal variation search (null-window re-search), iterative deepening |
| Max depth | 40 (`MAX_DEPTH`) |
| Transposition table | Dict per player, capped at 400,000 entries (`MAX_TABLE`). Stores (depth, bound kind, score, best move) |
| Eval cache | 200,000 entries per player. About 30–40% of leaf positions repeat within a search |
| Move ordering | TT move first, then history heuristic. Killer moves were tested and rejected (+10% nodes) |
| Late move reductions | From depth 3 (`LMR_DEPTH`), for moves after the 4th (`LMR_AFTER`): searched 1 ply shallower first, re-searched if they beat alpha |
| Threat extensions | +1 ply when the side to move must stop a line, only within the first 2 × depth plies of the iteration |
| Repetition | A position seen earlier in the game or on the search path is a draw, scored with contempt ≥ 1.0 (`CONTEMPT_FLOOR`) |
| Immediate checks | Wins in 1 and forced blocks are found before the full search |
| Win scores | `WIN_SCORE` 1e6. Anything above 9e5 (`WIN_BOUND`) is a proven win or loss |

**Speed:** about 449k nodes/s single-threaded with default features (v1: 559k, while the trained model with the network runs at about 0.75× the base speed). In the tournament that comes to about 265k nodes per move with 30 games running in parallel, and about 470k at low machine load.

**Speed work (Nov 27, `training/speed.py`, CPU time, same positions, depth 4):**

| Change | Effect | Kept |
|---|---|---|
| Evaluation cache | Fewer evaluations, same results | yes |
| Skip the mover's threats at leaves (always none) | Same results | yes |
| One-pass evaluation (differences computed directly) | Same score to 1e-14, 1.31× faster (trained), 1.15× (v1) | yes |
| "Captures first" at the last ply | Faster with v1's weights, slower with the trained model | no |
| Killer moves | +10% nodes to depth 5 | no |
| Late move reductions | −47% nodes to depth 5, +16.5 Elo | yes |

The depth-5 tree has a median of 82k nodes, smaller than a perfectly ordered tree without transpositions (about 127k), so move ordering is close to ideal.

<a id="t3-evaluation"></a>
## 3. Evaluation

Score = Σ wᵢ · (featureᵢ(us) − featureᵢ(them)) + network(position). It is computed from the side to move. `line_2` is fixed at 1.0 as the unit.

**Final weights (`spsa-031500`, frozen under the network):**

| Feature | Meaning | Weight |
|---|---|---|
| `visible` | Visible pieces | 4.501 |
| `line_1` | Open lines (no opponent piece on top) holding 1 of our visible pieces | −0.269 |
| `line_2` | Open lines holding 2 of our visible pieces (unit) | 1.000 |
| `threat_open` | Threats (3 of 4 visible) whose missing cell has no opponent piece on top | 2.778 |
| `threat_cover` | Threats whose missing cell holds an opponent piece we would have to gobble | 4.150 |
| `multi_threat` | More than one threat at once | 1.449 |
| `large_top` | Larges on the board | 1.183 |
| `control` | Our visible pieces on cells, weighted by how many lines pass through each | 0.121 |
| `large_control` | The same for our larges only | 1.291 |
| `gobbled` | Opponent pieces we have covered (gobbled) | −0.336 |
| `self_covered` | Our pieces covered by our own | 0.126 |
| `hand_S` / `hand_M` / `hand_L` | Pieces in hand per size | 3.083 / 4.204 / −0.480 |
| `pinned` | Our gobbling pieces that cannot move without uncovering an opponent line | −1.765 |
| `tempo` | Side to move | 1.310 |
| `FREE_LINES` (fortress term) | Tested Nov 29, made the agent weaker | 0 (off) |

**Network (`NET` constant):**
- **Inputs (136, one-hot):**
  - every (player, size, cell), covered or not
  - pieces in hand
  - the obstacle
- **Hidden layer:** 32 ReLU units, then 1 linear output.
- **Storage:** float16, base64-encoded in the file.
- **Speed:** the first layer is regrouped into per-byte lookup tables, so one evaluation costs about 19 row additions instead of a 136×32 matrix product.
- **Learned correction:** mean |correction| 0.76 eval units, max 7.47, small next to the hand-weighted features.

**Contempt:** the trained value is −2.747 (SPSA learned to like draws in self-play). At search time any contempt below 1.0 is raised to 1.0, so the agent plays for wins.

<a id="t4-training"></a>
## 4. Training ground (`training/`, Nov 27–28)

**Setup:**
- One SQLite database (`training/results/ground.db`), a job runner on 32 cores and a web dashboard.
- **Budget:** training games use a fixed 20,000 nodes per move (about 0.04 s) instead of a clock. That makes them reproducible and fast: about 8 CPU-s per game, about 13,700 games per hour on 30 cores.
- **Starting positions:** every game uses the referee's natural starts (random obstacle cell, random removed size) and is played in seat-swapped pairs.

| Job | Cores | Method | Volume |
|---|---|---|---|
| arena | 5 | Rates all agents. Favours agents with few games and close opponents. Hourly "oracle" = best agent at 5× nodes | 28,020 games |
| spsa | 10 | SPSA on 15 weights + contempt | 32,689 pairs (11-27 13:03 → 11-28 13:40) |
| gradient | 3 | Logistic regression of the 16 weights + a line-pattern table on recorded positions | 43 iterations, 18,776 games, 304,289 positions |
| nn-spsa | 4 | Network fitted on top of the best SPSA agent | 72 iterations, 20,154 games, 544,572 positions |
| nn-grad | 4 | Network on top of the best gradient agent | 66+ iterations, 19,096 games, 544,777 positions |
| evolve | paused | Population of 10: round robin, keep 3, crossover + mutation | 10,870 games, then paused (about 1.6 h per generation) to give its cores to the other jobs |
| realtime | 4 | Every 3 h, top 4 + v1 + oracle at 10 s per move on the real clock, flags strikes and moves > 1.9 s | 1,612 games |

**Total:** 111,248 games in the database. 85,507 reached the 100-ply cap, 25,675 ended on a line and 66 by revealing a line.

**Ratings:**
- Elo is fitted to all games at once (Bradley–Terry), with a draw counted as ½.
- v1 is fixed at 1000.
- Each agent gets a prior of 2 virtual draws against a 1000-rated player.

**League** (`training/league.py`), the fixed opponents the trained agents are also scored against, so they learn to beat weaker and differently styled bots, as in the class tournament:

| Opponent | Behaviour |
|---|---|
| deep | v1 at 4× nodes |
| aggressive | Likes threats, contempt +40 |
| defensive | Likes covering, contempt −40 |
| sloppy | 2nd–4th best move 25% of the time, never an immediate loss |
| blunder | The same at 50% |
| shallow | Depth 2 |
| greedy, random | Course baselines |

<a id="t4-spsa"></a>
### 4.1 SPSA
- **Parameters:** 15 weights + contempt (`line_2` fixed).
- **Each step:** perturb all parameters by ±c·Δ (Δ random ±1), play the "+" agent against the "−" agent, and move θ along the result.
- **Games per step:**
  - half of the steps play "+" against "−" directly;
  - in the other half, both play the same game pair against one league opponent (not the oracle or deep, which are 4–5× slower).
- **Schedule:** steps run continuously (about 900–1,000 pairs per hour, up from 410 before this change). The step size reaches its final value after 6,000 pairs.
- **Checkpoints:** `spsa-NNNNNN` every 500 pairs. `spsa-031500` is the base of the submission.

<a id="t4-gradient"></a>
### 4.2 Gradient (logistic regression)
- **Labels:** each iteration plays 600 games and records every position with two labels:
  - the mover's own search score (free, the search already ran)
  - the final result
- **Target:** 0.75 × sigmoid(search/20) + 0.25 × result, as in Stockfish's NNUE training (λ = 0.75).
- **Fit:** the 16 weights + a 4,096-entry pattern table per line kind, with numpy and Adam.
- **Iteration 43:**
  - loss 0.6878 against 0.6931 for a constant predictor and 0.6770 at the floor, so it explains 33% of the reachable loss
  - result accuracy 0.899
- `grad-0043` was one of the 5 finalists.

<a id="t4-nn"></a>
### 4.3 Network on top (nn-spsa)
- **Base:** the network is added to the frozen best SPSA agent (`spsa-031500`) and starts at exactly 0, so iteration 0 plays like its base.
- **Each iteration:**
  - plays 400 games, about 33k new positions;
  - refits only the network, so that sigmoid((base + network)/20) predicts the 0.75/0.25 target.
- **Iteration 72 (`nn-spsa-0072`):**
  - 544,572 positions
  - base loss 0.6915 → 0.6905 (validation 0.6905), floor 0.6756
  - it closed 6% of the gap to the floor
- **Time fairness:** the network makes the agent 0.75× as fast, so its node budget was cut to 15,039. Training comparisons stayed fair in time, not in nodes.
- **Takeaway:** the gain is small in loss terms. It showed up in game results (next section), not as a large evaluation change.

<a id="t4-selection"></a>
### 4.4 Selection (Nov 28, real clock)
The 5 best agents of each method played each other and the baselines at 2 s per move, 160 games each:

| Agent | Elo (v1 = 1000) | Score |
|---|---|---|
| **nn-spsa-0072** | **1104 ± 31** | **0.66** |
| spsa-032500 (spsa1) | 1100 ± 30 | 0.65 |
| grad-0043 (grad) | 1097 ± 30 | 0.65 |
| spsa-032000 (spsa2) | 1074 ± 30 | 0.62 |
| nn-grad-0066 (nn-grad) | 1068 ± 30 | 0.61 |
| sloppy | 942 ± 31 | 0.44 |
| shallow | 874 ± 33 | 0.35 |

The top 3 are within error of each other. These five are the "trained agents" used as test opponents ever since (`agents/*_agent.py`, with the old search).

**Nov 28 checkpoint** (submission with repetition, extensions and trap tiebreak; `training/milestone.py`, 24 games per opponent, 2 s, `--strict`):

| Opponent | W-D-L | S / M / L removed |
|---|---|---|
| greedy | 24-0-0 | 8-0-0 / 8-0-0 / 8-0-0 |
| shallow | 11-13-0 | 2-6-0 / 1-7-0 / 8-0-0 |
| sloppy | 10-14-0 | 1-7-0 / 2-6-0 / 7-1-0 |
| v1 | 8-16-0 | 1-7-0 / 0-8-0 / 7-1-0 |
| nn-spsa (old search) | 0-24-0 | |
| spsa1 (old search) | 0-23-1 | loss on removed-L |

This showed the main problem: removed-S/M games are almost always drawn.

<a id="t5-draws"></a>
## 5. Fortresses, practical play, opening book (Nov 29)

**Why removed-S/M games are drawn:**
- With a small or medium removed, each player keeps 3 larges, and a large can never be covered.
- 3 larges on well-chosen cells touch all 8 lines that avoid the obstacle, so no line can ever be completed: a **fortress**.
- With L removed (2 larges each) this is impossible, which is why removed-L games are won about 90% of the time against weaker bots.
- The evaluation, which has no fortress term, kept reporting +10 to +15 for 60 plies in dead-drawn positions.

**Practical move choice (`Searcher.practical`):**
- **Time split:** 80% of the time goes to the main search. The remaining 20% (`TRAP_SHARE`) compares the best move with up to 5 alternatives.
- **Soundness:** an alternative must keep a score above best − margin at depth reached − 1.
- **Difficulty:** the opponent's replies are ranked by a 2-ply search. A reply "loses" if we then win by force:
  - within 2 plies, or
  - by a threat chain of up to 3 moves (`VCF_DEPTH`), checked for its 6 favourite replies.

  Difficulty = Σ (probability of the reply) × (loses), with weights 0.35, 0.20, 0.12, 0.08, 0.06, 0.05.
- **Switch:** an alternative is played only if its difficulty is at least 0.1 above the best move's. Any move that gives the opponent a 3-move threat chain is dropped.
- **Margin by phase:**

  | Phase | Margin |
  |---|---|
  | Plies 0–11 | 0.5 |
  | Middlegame | 1.5, or 3.0 when stalling (our last 4 scores no better than the 4 before) |
  | Last 30 plies | 1.0 |
  | We are worse (score < −2) | 0 |

- **Danger scaling:** the margin is multiplied by 1 / 0.5 / 0.2 when 0 / 1–2 / more open lines lack one of our larges. It was added after the unscaled version lost 3 removed-L games to nn-spsa around ply 37.

**Results (`training/pool.py`, 96 games per opponent, all 48 setups × 2 seats):**

| Clock | Agent | shallow | sloppy | v1 | nn-spsa | Total | W/D/L |
|---|---|---|---|---|---|---|---|
| 0.5 s | before | 0.839 | 0.698 | 0.651 | 0.495 | 0.671 | 132/251/1 |
| 0.5 s | + practical choice | 0.828 | 0.703 | 0.656 | 0.495 | 0.671 | 134/247/3 |
| 0.5 s | + danger scaling | 0.854 | 0.682 | 0.646 | 0.500 | 0.671 | 134/247/3 |
| 0.5 s | + fortress eval term 1.5/line | 0.823 | 0.635 | 0.625 | 0.479 | 0.641 | 112/268/4 |
| 0.5 s | + danger scaling + deep book | 0.870 | 0.745 | 0.667 | 0.495 | 0.694 | 151/231/2 |
| 1.7 s | before | 0.755 | 0.682 | 0.641 | 0.495 | 0.643 | 112/270/2 |
| 1.7 s | **Nov 29 submission** | 0.839 | 0.714 | 0.641 | 0.505 | **0.674** | 135/248/1 |

<a id="t5-book"></a>
### 5.1 Opening book (`training/book.py`, `Book` class)
- **Symmetry:** a position, its 3 rotations and 4 mirror images share one key: the smallest of the 8 images, plus the side to move and the piece totals. The 48 setups reduce to 9 start positions. The stored move is mapped back through the inverse symmetry (`INVERSE`).
- **Deep step:**
  - as player 1: every position up to ply 2 (our move, then any reply)
  - as player 2: every position up to ply 3
  - each searched for 4 s instead of 1.7 s (depth 6–7)
  - 10,918 entries, 0.35 MB, embedded as the `BOOK` string
- **Trial step:** at ply 0 and at the 67 ply-1 positions that the test agents or our own agent actually reach, the 3 best candidates were played out against shallow, sloppy, v1 and nn-spsa. Each candidate got 16 games, from 4 symmetric frames.
- **Nov 30 update:** opening research in the dashboard (39 first moves × 8 opponents × 10 games at 20k nodes, 398k recorded continuations) changed 10 of the 10,918 entries.
- **Result:** measured alone the update changed nothing (−0.008 ± 0.013 points per game, 717 paired games). The book's value came from the Nov 29 deep step.

<a id="t6-opponent"></a>
## 6. Opponent model (Nov 30, `training/patches/opponent_model.py`)

**Goal:**
- Don't spend 20% of each move on trap search, or give up up to 1.5–3 points, against an opponent that never falls for traps.
- Don't play risky moves before we know who we're playing.

**Measurement (free, no extra search):**
1. After our search, the TT entry of the position we leave holds our predicted reply and our expected score (the root score).
2. On our next turn we find which reply the opponent actually played.
3. A reply counts only if the opponent had a real choice: we were not threatening to win, and it had at least 2 replies that don't lose at once.
4. The gain is our new root score minus the expected score. A gain of 1.5 or more (`MISTAKE_GAIN`) is a mistake.

**Why not exact move matching:**
- Strong agents and our own agent matched our predicted move only 30–39% of the time, because many moves are equally good. That doesn't separate strong from weak.
- The score gain does separate them: per-move mistake rate 6.9% for spsa1 against 2.7% for nn-spsa. Part of that is evaluation disagreement with our network, not real errors.

**Rule:** risky play (practical choice + traps) is on only when all of these hold:
- ply ≥ 28 (`DECIDE_PLY`)
- mistakes ≥ 3 (`WEAK_AFTER`)
- mistakes ≥ 20% of our searched turns (`WEAK_RATE`)

Otherwise the full 1.85 s goes to the main search (best move only). The judgement is updated every turn, in both directions.

**Calibration (share of games flagged weak, Nov 30 real-clock games):**

| Opponent | Count rule (≥ 3 mistakes) | Rate rule (submitted) |
|---|---|---|
| shallow | — | 54% |
| sloppy | — | 52% |
| v1 | — | 45% |
| spsa1 | 61% (flagged from ply 56 on) | 10% |
| spsa2 | 46% | 7% |
| grad | — | 9% |
| nn-grad, nn-spsa | — | 1% |

**Check on the same 300 games (rate rule vs count rule):**

| Opponent | Rate W-D-L | Count W-D-L | Risky on (rate) |
|---|---|---|---|
| blunder | 27-23-0 | 28-22-0 | 25/50 |
| shallow | 34-16-0 | 41-9-0 | 28/50 |
| sloppy | 21-29-0 | 14-36-0 | 24/50 |
| spsa1 | 0-50-0 | 1-48-1 | 4/50 |
| spsa2 | 1-49-0 | 0-49-1 | 4/50 |
| v1 | 13-37-0 | 18-32-0 | 25/50 |

- Paired difference: −0.007 ± 0.026 points per game, within noise.
- The rate rule removed both losses to the spsa agents. Safety came first.

<a id="t7-time"></a>
## 7. Time management

| Version | Soft stop | Hard stop | Result |
|---|---|---|---|
| Nov 28–29 | 1.70 s (`SAFETY_MARGIN` 0.3) | — | 0 strikes. Median move 1.68 s, max 1.78 s |
| Nov 30 test | 1.90 s | 1.95 s | 1 strike in about 35k moves (900 games) |
| **Submission** | **1.85 s** | **1.90 s** (`HARD_MARGIN` 0.10) | 0 strikes in 1,840 games. Median 1.850 s, p99.9 1.91 s, max 1.955 s |

- **Timer:** every check uses `time.perf_counter()` from the start of `step()`.
- **Soft stop:** at 1.85 s (`SAFETY_MARGIN` 0.15) the search stops, and the deepest completed iteration's move is played. The practical choice and the trap search share this budget.
- **Hard stop:** no search node starts after 1.90 s.
- **Why a strike matters:** a strike replaces our move with a random one, so the extra 0.05 s isn't worth the risk.
- **Load:** the time above 1.9 s comes from process scheduling with 30 games in parallel. At low load the max was 1.884 s.

<a id="t8-method"></a>
## 8. Test method (`training/booktest.py`)

- **Referee:** the official `world.World` + `runners.SubprocessRunner`, the same code as `simulator.py --strict` and the tournament. Each agent runs in its own sandboxed process with the address-space limit, the 2 s soft limit, strikes and forfeits.
- **Setups:** 48 (16 obstacle cells × 3 removed sizes), each with a fixed seed (`simulator.find_seed`). For each opponent, game i uses setup `(i // 2) % 48` with our agent in seat `1 + i % 2`.
- **Paired comparisons:** every version tested with the same `--games` meets the same boards in the same seats. Differences are means of per-game differences with a 95% interval (1.96 · sd / √n).
- **Hardware:** i7-12650H, 16 GB, 29–30 games in parallel (8 for the low-load run). `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`, otherwise numpy's threads exceed the memory limit at startup.
- **Recorded per game:**
  - result and end reason
  - every move time of our agent, strikes
  - peak RSS of both agents
  - one line per searched move: ply, depth, nodes, score, risky on/off, mistakes so far
- **Test opponents:**
  - greedy, shallow, sloppy, v1
  - the 5 trained agents (grad, spsa1, spsa2, nn-grad, nn-spsa)
  - random
  - 3 league styles exported as files: blunder, aggressive, defensive

<a id="t9-results"></a>
## 9. Results (Nov 30)

**Submission (`om`, count rule; the rate rule differs only in the risky switch) against the 9-agent pool, 900 games:**

| Opponent | W-D-L (pts) | as P1 | as P2 | removed S | M | L |
|---|---|---|---|---|---|---|
| greedy | 100-0-0 (1.000) | 50-0-0 | 50-0-0 | 34-0-0 | 34-0-0 | 32-0-0 |
| shallow | 75-25-0 (0.875) | 42-8-0 | 33-17-0 | 19-15-0 | 24-10-0 | 32-0-0 |
| sloppy | 34-66-0 (0.670) | 17-33-0 | 17-33-0 | 4-30-0 | 7-27-0 | 23-9-0 |
| v1 | 33-67-0 (0.665) | 16-34-0 | 17-33-0 | 3-31-0 | 6-28-0 | 24-8-0 |
| grad | 2-97-1 (0.505) | 0-50-0 | 2-47-1 | 0-34-0 | 0-34-0 | 2-29-1 |
| nn-grad | 1-98-1 (0.500) | 0-50-0 | 1-48-1 | 0-34-0 | 0-34-0 | 1-30-1 |
| nn-spsa | 2-98-0 (0.510) | 2-48-0 | 0-50-0 | 0-34-0 | 0-34-0 | 2-30-0 |
| spsa1 | 1-97-2 (0.495) | 0-49-1 | 1-48-1 | 0-34-0 | 0-34-0 | 1-29-2 |
| spsa2 | 0-99-1 (0.495) | 0-49-1 | 0-50-0 | 0-34-0 | 0-34-0 | 0-31-1 |
| **Total** | **248-647-5 (0.635)** | | | | | |

End reasons: 251 lines, 647 reached the 100-ply cap, 2 lines revealed. All 5 losses came on removed-L boards against trained agents. The rate rule (section 6) removed the spsa ones.

**Comparisons on the same games:**

| Comparison | Games | Δ pts/game | Better / worse |
|---|---|---|---|
| Opponent model − (book + 1.9 s, no model) | 900 | +0.011 ± 0.010 | 56 / 36 |
| Opponent model − Nov 29 submission | 717 | +0.001 ± 0.012 | 41 / 39 |
| Nov 30 book − Nov 29 book (both 1.9 s) | 717 | −0.008 ± 0.013 | — |
| League bots: opponent model − Nov 29 submission | 400 | +0.014 ± 0.022 | 47 / 36 |
| Rate rule − count rule | 300 | −0.007 ± 0.026 | — |

**Reference totals:**
- book + 1.9 s, no opponent model: 226-671-3 (0.624)
- Nov 29 submission: 200-512-5 (0.636) over 717 games

**Head-to-head, submission vs Nov 29 submission, 200 games:** 4-194-2 (0.505). All 6 decisive games were on removed-L boards.

**League bots, 400 games:**

| Opponent | Submission | Nov 29 submission |
|---|---|---|
| random | 100-0-0 | 100-0-0 |
| blunder | 64-36-0 (0.820) | 57-43-0 (0.785) |
| aggressive | 28-72-0 (0.640) | 28-72-0 (0.640) |
| defensive | 23-77-0 (0.615) | 19-81-0 (0.595) |
| **Total** | **215-185-0 (0.769)** | 204-196-0 (0.755) |

**Official grading command** (`simulator.py --player_1 random_agent --player_2 student_agent --autoplay --strict`, 100 games): 100-0-0. Max step 1.90 s, mean 1.19 s, 0 timeouts, illegal moves or exceptions.

**Safety (our agent):**

| Run | Games | Strikes | Forfeits | Median move | p99.9 | Max | Mean RSS | Max RSS |
|---|---|---|---|---|---|---|---|---|
| pool (om) | 900 | 0 | 0 | 1.850 | 1.909 | 1.955 | 243 MB | 300.8 MB |
| head-to-head | 200 | 0 | 0 | 1.850 | 1.897 | 1.925 | 259 MB | 291.0 MB |
| league | 400 | 0 | 0 | 1.850 | 1.910 | 1.928 | 222 MB | 288.1 MB |
| low load | 40 | 0 | 0 | 1.850 | 1.874 | 1.884 | 268 MB | 286.4 MB |
| rate check (om2) | 300 | 0 | 0 | — | — | 1.935 | — | 291.8 MB |

Validator (`validate_submission.py`): PASS, init 0.02 s, 200 MB after load.

<a id="t9-depth"></a>
### 9.1 Search depth (23,561 searched moves, pool run, 30 games in parallel)

| Plies | Mean depth | Median | 90th pct | Max | Nodes/move |
|---|---|---|---|---|---|
| 0–11 | 5.1 | 5 | 6 | 7 | 265k |
| 12–27 | 5.0 | 5 | 6 | 8 | 264k |
| 28–49 | 6.1 | 6 | 8 | 40 | 273k |
| 50–74 | 7.1 | 7 | 9 | 40 | 283k |
| 75–99 | 5.8 | 6 | 8 | 25 | 245k |

- **Low load (8 games in parallel):** about 470k nodes per move and median depth 6 from the opening on, but max depth only 12 (40 games).
- **Depth 40:** reached in 26 moves, closed endgames where the tree collapses.
- **Effective branching factor:** about 4. 1.8× the nodes gave +0.5 ply.
- **Risky play switched on:** 245 of 596 logged games. By opponent:
  - weaker bots: shallow 37/63, sloppy 43/66, v1 43/66
  - trained agents under the count rule: spsa1 41/67, nn agents 11–17/68
  - under the submitted rate rule spsa1 and spsa2 drop to 4/50.

<a id="t10-negative"></a>
## 10. Negative results and rejected ideas

| Idea | Outcome |
|---|---|
| Evolution (population of 10, crossover + mutation) | Paused early: 1.6 h per generation was too slow for the time left. SPSA and the networks got its cores |
| Killer moves, "captures first" ordering | More nodes or slower with the trained model |
| Fortress term in the evaluation (1.5 per free line) | 0.641 vs 0.671 at 0.5 s, more losses. Left at 0 |
| Practical choice without danger scaling | Lost 3 removed-L games to nn-spsa around ply 37 |
| Root threat-chain search (`ROOT_VCF` 5) | Never fired. The main search already finds those wins |
| Nov 30 book update alone | −0.008 ± 0.013, no gain |
| Time limit 1.9 / 1.95 s | 1 strike in 900 games, so moved to 1.85 / 1.90 s |
| Exact-match opponent prediction | 30–39% matches even for strong agents, so it can't separate strong from weak |
| Count-only weak rule | Flagged spsa1 in 61% of games and lost to it. Replaced by the rate rule |
| Opponent top-3 pruning | Not built. With branching about 4, pruning to 3 replies at opponent nodes gains under 1 ply, and misses the "second-best" replies strong agents often choose |
| Replacing the base model with spsa1/spsa2 | Not done before the deadline. The trained agents are within error of each other (1100 vs 1104 Elo) |

**Open problem:** removed-S/M games against competent opponents end in fortress draws, which caps the score at about 0.5 against them. Wins come from removed-L boards and from opponents who make mistakes.

<a id="t11-files"></a>
## 11. Files

| Path | What |
|---|---|
| `agents/student_agent.py` | Submission (= `training/versions/opponent-model-rate.py`) |
| `agents/README.md`, `training/README.md` | Longer write-ups of the engine and training ground |
| `training/core_agent.py`, `jobs.py`, `league.py`, `db.py` | Training agent, jobs, league, Elo |
| `training/patches/*.py` | Scripted changes: draw_aware, book, timing, opponent_model |
| `training/book.py`, `openings.py` | Opening book builder and opening research |
| `training/booktest.py`, `pool.py`, `milestone.py` | Real-clock test harnesses |
| `training/results/booktest/REPORT.md`, `REPORT_rate.md` | Raw Nov 30 tables (not tracked in git) |
| `training/results/ground.db` | All training games, agents and progress (not tracked) |
