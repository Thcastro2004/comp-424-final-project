# Agents

| File | Registry name | What it is |
|---|---|---|
| `student_agent.py` | `student_agent` | **The submission.** Trained agent `nn-spsa-0072` with the current search (below). |
| `v1_agent.py` | `v1_agent` | The previous student agent (Nov 27): hand-set weights, plain alpha-beta. Same code as `training/versions/v1.py`. |
| `sloppy_agent.py` | `sloppy_agent` | Baseline: hand-set weights (like v1) with the current search, plays its 2nd–4th best move 25% of the time (never a move that loses at once). |
| `shallow_agent.py` | `shallow_agent` | Baseline: hand-set weights with the current search, but only 2 plies deep. |
| `greedy_agent.py`, `random_agent.py`, `human_agent.py` | | The course's baselines. |
| `spsa1_agent.py`, `spsa2_agent.py`, `nn_spsa_agent.py`, `grad_agent.py`, `nn_grad_agent.py` | `spsa1-agent`, ... | The 5 candidates of the Nov 28 real-clock test (`spsa-032500`, `spsa-032000`, `nn-spsa-0072`, `grad-0043`, `nn-grad-0066`), with the search **from before** the repetition, extension and trap changes. `nn_spsa_agent.py` is therefore the student agent's model with the old search. |

All files except the course baselines are generated from `training/core_agent.py` (or `training/versions/v1.py`). To rebuild the submission: `make export AGENT=nn-spsa-0072`, then copy `training/results/export/student_agent.py` here. A copy of the previous submission is in `training/versions/student-before-nn-spsa.py`.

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

RESULTS_PLACEHOLDER
