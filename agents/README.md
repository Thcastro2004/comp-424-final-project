# Agents

| File | Registry name | What it is |
|---|---|---|
| `student_agent.py` | `student_agent` | **The submission.** Trained agent `nn-spsa-0072` with the current search, draw-aware move choice and an opening book (below). |
| `v1_agent.py` | `v1_agent` | The previous student agent (Nov 27): hand-set weights, plain alpha-beta. Same code as `training/versions/v1.py`. |
| `sloppy_agent.py` | `sloppy_agent` | Baseline: hand-set weights (like v1) with the current search, plays its 2nd–4th best move 25% of the time (never a move that loses at once). |
| `shallow_agent.py` | `shallow_agent` | Baseline: hand-set weights with the current search, but only 2 plies deep. |
| `greedy_agent.py`, `random_agent.py`, `human_agent.py` | | The course's baselines. |
| `spsa1_agent.py`, `spsa2_agent.py`, `nn_spsa_agent.py`, `grad_agent.py`, `nn_grad_agent.py` | `spsa1-agent`, ... | The 5 candidates of the Nov 28 real-clock test (`spsa-032500`, `spsa-032000`, `nn-spsa-0072`, `grad-0043`, `nn-grad-0066`), with the search **from before** the repetition, extension and trap changes. `nn_spsa_agent.py` is therefore the student agent's model with the old search. |

All files except the course baselines are generated from `training/core_agent.py` (or `training/versions/v1.py`). To rebuild the submission: `make export AGENT=nn-spsa-0072`, then copy `training/results/export/student_agent.py` here. Copies of earlier submissions: `training/versions/student-before-nn-spsa.py`, `training/versions/student-before-draw-aware.py` (before Nov 29).

## How the student agent works

It is one file, using only numpy and the standard library. All learned values are written into it as constants. It has five parts:

1. **Lines and Board.** A position is six 16-bit integers: one bitboard per player and piece size, where a bit is set when that piece is on the cell, visible or covered. Precomputed tables give, for any group of cells, the winning lines that pass through it. This makes move generation, "can someone win now", and the threat count bit operations instead of loops over the board.
2. **Evaluator.** It scores a position from the side to move. The score is the sum of three parts:
   - **16 weighted features**, each counted as ours minus theirs:
     - visible pieces
     - lines one or two pieces short of a win
     - open and coverable threats, and multiple threats at once
     - larges on the board
     - line control
     - gobbled and self-covered pieces
     - pieces in hand per size
     - pinned pieces
     - tempo
   - **A small neural network** that corrects the weights:
     - inputs: 136 on/off values (every piece on every cell, pieces in hand, obstacle)
     - 32 hidden ReLU units, then 1 output
     - stored as base64 float16
     - its first layer is regrouped into per-byte lookup tables, so one evaluation costs about 19 row lookups.
   - An optional learned table per line pattern. This model doesn't use it.
3. **Searcher.** Negamax alpha-beta with:
   - iterative deepening under a 1.7 s budget (0.3 s safety margin on the 2 s limit)
   - principal variation search
   - a transposition table capped at 400,000 entries, to stay well under the memory limit
   - history move ordering
   - late move reductions
   - immediate win and loss checks

   Three additions (Nov 28) aim at beating weaker bots instead of drifting into draws:
   - **Repetition = draw.** A position seen before in the game or on the current search path is scored as a draw, with a contempt of at least 1.0. The agent sees a draw as slightly bad, so it stops shuffling pieces in positions it believes it is winning.
   - **Threat extensions.** When the side to move must stop a line, the search looks one ply further. Extensions only happen in the first 2 × depth plies of each iteration, so the search cannot run away. These forcing sequences are where wins against weaker bots come from.
   - **Trap tiebreak.** 20% of the move time goes to a last check:
     - It takes the best move and up to 5 alternatives.
     - An alternative counts only if its score is at most 1.5 below the best one.
     - For each move it counts how many of the opponent's replies lose to a forced win within 2 plies.
     - It plays the alternative only if that share is at least 10 points higher than the best move's.
4. **StudentAgent.step.** It turns the board into bitboards, records the position for repetition, searches, and returns a `Move`.

## How it was trained

The training code is in `training/` (see `training/README.md`): a SQLite-backed training ground with a dashboard. Games in training use a fixed budget of 20,000 nodes per move, about 0.04 s, so millions of positions fit in a few days on 32 cores.

1. **v1 (Nov 27).** Hand-set weights for 4 features, used as the 1000-Elo anchor.
2. **core agent.** v1 plus 12 new features, initially at weight 0, so it starts out playing exactly like v1. Speed work came next (bitboard tables, then late move reductions).
3. **SPSA (`spsa-031500`).** Simultaneous perturbation stochastic approximation tuned 15 weights plus contempt (`line_2` is fixed as the unit) over 31,500 game pairs:
   - Each step plays the "+" and "−" perturbations against each other, or both against a fixed league opponent.
   - The league: deeper v1, aggressive, defensive, sloppy, blunder, shallow, greedy and random.
   - The league is there so the weights learn to beat differently styled and weaker bots, not only copies of themselves.
4. **Network on top (`nn-spsa-0072`).** The network was fitted on top of the frozen SPSA weights:
   - Each iteration plays 400 games and records the positions, 544,572 in total.
   - Each position's target is 75% the mover's own search score and 25% the game result, as in Stockfish's network training.
   - The network is fitted (numpy, Adam) so that sigmoid((weights + network) / 20) predicts that target.
   - The network starts at exactly 0, so iteration 0 plays like its base.
   - This is iteration 72.
5. **Selection.** The 5 best agents of each method played a real-clock tournament (2 s per move, 160 games each) against each other, v1, sloppy, shallow and greedy:

   | Agent | Elo (v1 = 1000) | Score |
   |---|---|---|
   | **nn-spsa-0072** | **1104 ± 31** | **0.66** |
   | spsa-032500 | 1100 ± 30 | 0.65 |
   | grad-0043 | 1097 ± 30 | 0.65 |
   | spsa-032000 | 1074 ± 30 | 0.62 |
   | nn-grad-0066 | 1068 ± 30 | 0.61 |
   | sloppy | 942 ± 31 | 0.44 |
   | shallow | 874 ± 33 | 0.35 |

   nn-spsa-0072 came first, narrowly. After that test the three search additions above were added, and the agent was exported with them.

Note: the trained contempt is −2.75 (it preferred draws). The search raises any contempt below 1.0 to 1.0, so the submitted agent plays for wins.

## Checkpoint test (Nov 28)

`env/bin/python training/milestone.py` plays the student agent against the baselines in this folder:
- real 2 s clock, through `simulator.py --strict` (every agent in its own process, with the tournament limits)
- 12 seat-swapped pairs per opponent, 24 games each
- setups cycle over removed S/M/L and corner, edge and centre obstacles

The raw games are in `training/results/milestone/`.

Results (student agent's wins / draws / losses):

| Opponent | Games | W | D | L | Removed S | Removed M | Removed L |
|---|---|---|---|---|---|---|---|
| greedy_agent | 24 | 24 | 0 | 0 | 8-0-0 | 8-0-0 | 8-0-0 |
| shallow_agent | 24 | 11 | 13 | 0 | 2-6-0 | 1-7-0 | 8-0-0 |
| sloppy_agent | 24 | 10 | 14 | 0 | 1-7-0 | 2-6-0 | 7-1-0 |
| v1_agent | 24 | 8 | 16 | 0 | 1-7-0 | 0-8-0 | 7-1-0 |
| nn-spsa-agent (same model, old search) | 24 | 0 | 24 | 0 | 0-8-0 | 0-8-0 | 0-8-0 |
| spsa1-agent (spsa-032500, old search) | 24 | 0 | 23 | 1 | 0-8-0 | 0-8-0 | 0-7-1 |

No strikes, longest move 1.75 s. All draws reached the 100-ply cap.
- **Weaker baselines:** no losses.
- **Trained agents with the old search:** the student draws, with 1 loss in 48 games (to spsa1 on a removed-L start), so the new search doesn't make it weaker against strong play. Against equal-strength agents, though, the new search alone doesn't convert draws into wins either.
- **Removed-L setups:** the agent wins 22 of 24 against v1, sloppy and shallow.
- **Removed-S and removed-M setups:** mostly drawn. That is the gap the opening book and further work should close. The target was 75% wins against v1; the current result is 33%.

## Draw awareness and opening book (Nov 29)

The Nov 28 checkpoint drew most removed-S and removed-M games against v1, sloppy and shallow. Two changes target those draws. Both follow the plan written with Codex. Each is a scripted edit in `training/patches/`, applied to both `training/core_agent.py` and the submission.

### Why those games are drawn: fortresses

When a small or medium is removed, each player keeps **3 larges**. A large can never be covered, so every line through an opponent large is closed until that large moves. Three larges on well-chosen cells touch all 8 lines that avoid the obstacle. For example, with the obstacle on (0, 1), larges on (1, 3), (2, 2) and (3, 0) do. Then nobody can ever win. v1 and our agent both build this naturally. In a traced game, our agent's evaluation read +10 to +15 for 60 plies in such a dead position. With a large removed, 2 larges per player cannot close every line, which is why removed-L games are won about 90% of the time.

### 1. Draw-aware, practical move choice (`Searcher.practical`, replaces `trappiest`)

After the main search (80% of the move time), the agent chooses between the best move and up to 5 alternatives. Each move gets two judgements:

1. **How good is it against the best defence?** An alternative must pass the full search (depth reached − 1) with a score above best − margin.
2. **How hard is it to answer?** The opponent's replies are ranked the way a shallow player sees them (a 2-ply search). A reply "loses" if we then win by force:
   - within 2 plies, or
   - for the 6 replies the opponent likes most, by a **chain of threats** up to 3 moves long (`Searcher.vcf`, "victory by continuous forcing", as in gomoku). That is 6+ plies, beyond most opponents' horizon.

   The move's difficulty is the chance that the opponent picks a losing reply. Its favourite replies weigh most (0.35, 0.2, 0.12, ...).

An alternative is played if its difficulty beats the best move's by 0.1. A move after which the *opponent* has a 3-move threat chain is dropped, the best move included.

The **margin** is where draw awareness comes in:

| | Margin |
|---|---|
| Opening (plies 0–11) | 0.5: keep a small, safe edge |
| Middle game | 1.5, or 3.0 when the game is *stalling*: our last 4 search scores are no better than the 4 before |
| Last 30 plies | 1.0: only clear chances |
| We are worse (score < −2) | 0: play the best move, a draw is a good result |

The margin is then scaled by danger: the number of open lines without one of *our* larges, i.e. lines the opponent could still win on.

| Lines the opponent could still win on | Scale |
|---|---|
| 0 (our fortress is complete) | × 1 |
| 1–2 | × 0.5 |
| more | × 0.2 |

This scaling was added after the first version (no scaling) lost 3 removed-L games to nn-spsa around ply 37. Those positions were sharp, and the 1.5–3 points it gave up were real.

Before the main choice, the agent also looks for its own threat chain of up to 5 moves (a third of the remaining time). In testing this never fired: the threat chains it finds are already within the main search's reach.

### 2. Opening book (`Book`, built by `training/book.py`)

- **Positions up to symmetry.** A position, its rotations and its mirror images share one entry: the smallest of the 8 images, plus the side to move and the piece totals. So the 48 setups need only 9 start positions. A cell group is mapped by two byte lookups. The stored move is mapped back by the inverse symmetry and checked for legality before it is played.
- **Deep entries.** Every position up to ply 2 as player 1 (our book move, then any reply) and up to ply 3 as player 2 (any first move, our book move, any reply) was searched for 4 s instead of 1.7 (depth 6–7). That gives **10,918 entries, 0.35 MB**.
- **Trials.** At ply 0, and at the 67 ply-1 positions that the pool opponents or our own agent actually reach, the 3 best candidate moves were played out. The ordinary agent continued the game against shallow, sloppy, v1 and nn-spsa, from 4 symmetric frames: 16 games per candidate, 3,552 games at 0.5 s/move. A candidate replaced the deep move only if it scored clearly more (at least +0.08 and 1.5 standard errors) with no more losses. **4 entries changed:** our first move with a centre obstacle and a large removed, and 3 replies as player 2.

### Results

`training/pool.py`: every opponent from all 48 natural starts in both seats, 96 games per opponent. Points: win 1, draw ½.

| Clock | Agent | shallow | sloppy | v1 | nn-spsa | Total | W / D / L |
|---|---|---|---|---|---|---|---|
| 0.5 s | before (Nov 28 search) | 0.839 | 0.698 | 0.651 | 0.495 | 0.671 | 132 / 251 / 1 |
| 0.5 s | + practical move choice (no danger scaling) | 0.828 | 0.703 | 0.656 | 0.495 | 0.671 | 134 / 247 / 3 |
| 0.5 s | + danger scaling | 0.854 | 0.682 | 0.646 | 0.500 | 0.671 | 134 / 247 / 3 |
| 0.5 s | + fortress term in the evaluation (1.5 per line) | 0.823 | 0.635 | 0.625 | 0.479 | 0.641 | 112 / 268 / 4 |
| 0.5 s | + danger scaling + deep book | 0.870 | 0.745 | 0.667 | 0.495 | **0.694** | 151 / 231 / 2 |
| **1.7 s (real)** | before | 0.755 | 0.682 | 0.641 | 0.495 | 0.643 | 112 / 270 / 2 |
| **1.7 s (real)** | **submission** (danger scaling + book with trials) | **0.839** | **0.714** | 0.641 | 0.505 | **0.674** | **135 / 248 / 1** |

- Greedy is left out of the totals. It loses every game to both versions (95–96 of 96).
- At the real clock the submission scores **+0.031** (about 1.5 standard errors) with no extra losses. Most of the gain is against shallow and sloppy.
- The practical move choice alone is neutral at 0.5 s. The book is the bigger part.
- The fortress term in the evaluation made the agent worse. It is in the code but set to 0 (`FREE_LINES`).
- Still open: removed-S/M games against v1 (4 wins in 64). Breaking an established fortress needs the opponent to move a large, and v1 rarely does.
