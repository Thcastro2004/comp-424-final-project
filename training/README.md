# Training ground

These are local tools for training and comparing agents. They are not submitted. Only `agents/student_agent.py` is submitted, and it never imports anything from here. Run every command from the repository root with the project's Python 3.11 (`env/bin/python`).

## Quick start

```bash
training/run_all.sh            # start every job + the dashboard in the background
```

Then open **http://127.0.0.1:8426**. On the dashboard you can follow progress and start or stop each job.

```bash
training/run_all.sh status     # what is running
training/run_all.sh stop       # stop everything (jobs finish the game pairs they are playing)
```

Jobs resume where they stopped. Everything is stored in `training/results/`: the database `ground.db`, the pattern tables `models/*.npy`, gradient data `gradient/`, and the logs `logs/<job>.log`. Delete that folder to start over.

To submit a trained agent:

```bash
env/bin/python training/export.py <agent-id>        # writes training/results/export/student_agent.py and validates it
cp training/results/export/student_agent.py agents/student_agent.py
```

## The pieces

| File | What it is |
|---|---|
| `core_agent.py` | The trainable agent. It is `v1` plus 12 new evaluation features (weight 0 by default), an optional learned value per line pattern, and style settings (contempt, depth cap, deliberate errors). With the defaults it plays exactly like v1: checked with identical node counts and mirrored games. |
| `jobs.py` | The five jobs (below). |
| `league.py` | Fixed opponents every trained agent is measured against. |
| `db.py` | SQLite storage and the Elo fit. |
| `pipeline.py` | Starts and stops jobs in the background, sharing out the cores. |
| `server.py`, `web/index.html` | The dashboard. |
| `export.py` | Trained agent → submission file, then the official validator. |
| `match.py`, `bench.py`, `speed.py`, `gg.py` | One-off A vs B matches, a nodes-to-depth benchmark, a fair CPU-time speed comparison (works while training runs), shared game code. |
| `versions/` | Frozen copies to compare against: `v1.py` (the anchor at 1000 Elo), `core0.py` (the first core agent), `core1.py` (after the speed work), `core2-lmr.py` (with late move reductions). |
| `pool.py` | One agent file against the baseline pool (shallow, sloppy, v1, nn-spsa, greedy) from natural starts: all 48 setups, both seats, W/D/L per opponent and removed size. `--movetime 0.5` for quick tests, no `--movetime` for the real clock. |
| `book.py` | Builds the opening book: `deep` (long searches of every opening position, up to symmetry), `trial` (plays out the best candidate moves against the pool), `write` (picks each entry's move, writes `results/book/book.txt`). |
| `patches/draw_aware.py`, `patches/book.py` | The Nov 29 changes as scripted edits, so the same change goes into `core_agent.py` and a submission file: `draw_aware.py SRC DST`, then `book.py SRC DST results/book/book.txt`. |
| `versions/` (Nov 29) | `student-before-draw-aware.py` (the submission before the Nov 29 work), `draw-aware.py` (draw-aware search, no book), `final.py` (draw-aware search + book: the new submission), `da-deepbook.py` (the 0.5 s test with the deep book before trials), `draw-aware-book.py` (empty book: the agent `book.py` builds and trials with), `core4-before-draw-aware.py` (core_agent.py before Nov 29). |

## The jobs

### Opening research

Open the explorer from the dashboard at [Opening explorer](http://127.0.0.1:8426/openings).
Drag a reserve or board piece to a legal destination, or click the piece and destination.
Manual exploration follows the game rules through the final move, including the 100-ply draw cap.
Top search lines are ranked by the evaluation for the player to move, at a shared search depth.
Click a first move to play it, or expand the line and click a later move to play through it.
The explorer also marks the submitted agent's choice from its book or normal timed search.
Expand Research details to see the job settings and the games saved for each position test.

The continuation table shows evaluations, the games in which each move was chosen, and win,
draw, and loss counts from the mover's perspective. The played counts include both players.
Sort by win rate, play frequency, or sample size, and use the result-source filter to view
naturally chosen moves or forced tests. Symmetric continuations share results. Earlier trials
keep their recorded outcomes for the forced candidate. Their later moves were never saved.

- **Run test games** plays the current position or queued selections. Check candidate moves
  to force each one and play the rest of the game. With no moves checked, each opponent plays
  the requested number of games in each seat. The budget and opponents come from the research
  settings. Choose a comparison to reuse its settings. Samples accumulate for the same agent
  versions, roster, and budget. Orientations and seeds vary by sample. A deterministic matchup
  may repeat the same outcome in a previously tested orientation.
- **Start / resume first-move sweep** plays every distinct highlighted opening as Player 1.
  The default is small removed across the three obstacle classes, with 39 moves, 10 games per
  move against each of eight opponents, 20,000 nodes per turn, and 30 workers. The removed-size
  selector also offers all nine setups for 117 moves. Resuming fills missing games for the same
  agent versions, opponents, and budget.
- **Research replies here** and **Research a full opening tree** screen moves with fixed-depth
  search before playing games. A timed budget uses an in-process wall clock.
- **Deepen balanced positions** starts from previously tested positions where Player 1 earned
  35–65% of self-play points in the selected comparison. Use a last-move limit beyond those
  positions. The continuation table shows immediate winning cells and lines with at least two
  attacking pieces and no opposing large.
- **Export opening book** downloads `book.txt` in the existing book format, with the requested
  ranked move where the game minimum is met. The JSON download keeps the top alternatives and
  their results. To build an agent from the text export, pass it to `training/patches/book.py` with
  `training/versions/draw-aware.py` as the source.

| Job | Cores (of 32) | What it does | Output |
|---|---|---|---|
| **arena** | 5 | Plays game pairs between all current agents so each one gets a rating. It favours agents with few games and opponents of similar strength. Every hour it makes the best agent the **oracle**: the same agent with 5× the nodes. | Ratings, oracle |
| **spsa** | 10 | Tunes 15 weights + contempt (`line_2` fixed as the unit). One set of numbers drifts toward what wins. Half the steps are "+" against "−" directly. In the other half, both play the same pair against one league opponent (not the oracle or deep: they are 4–5× slower). Steps run continuously, and the step size reaches its final value after 6,000 pairs. | `spsa-NNNNNN` every 500 pairs |
| **evolve** | paused | A population of 10 plays a round robin (100 games per pairing) plus 10 games against each league opponent. The best 3 are kept and the rest are replaced by children (crossover + mutation). | `evo-gGGG-II` |
| **gradient** | 3 | Plays 600 games and records every position with two labels: the score the mover's own search gave it (free, since the search already ran) and the final result. The target is 75% search, 25% result (`--lam`), as in Stockfish's network training. It then fits the 16 weights + a pattern table so that sigmoid(eval / 20) predicts the target (logistic regression with Adam, numpy only). "Gap closed" on the dashboard says how far the fit got from a constant guess toward the best possible loss. | `grad-NNNN` per iteration |
| **nn-spsa**, **nn-grad** | 4 each | A small neural network (136 inputs: every piece on every cell, covered or not, the pieces in hand, the obstacle → 32 hidden → 1) **added on top of** the best SPSA / gradient agent. Each iteration plays 400 games, records the raw positions, re-picks the best agent of the base method (like the oracle), and fits only the network so that sigmoid((base + network) / 20) predicts the same target as the gradient job. The network starts at exactly 0, so iteration 0 plays like its base. Both jobs learn from each other's positions too. The network makes the search about 1.4–1.6× slower, so each checkpoint gets that many fewer nodes in the fast pool (measured every iteration): otherwise the arena would overrate it. `export.py` embeds the network (`NET`, base64 float16). | `nn-spsa-NNNN`, `nn-grad-NNNN` |
| **realtime** | 4 | Every 3 hours: the top 4, v1 and the oracle at **10 s per move** on the real clock. Flags strikes and moves over 1.9 s. | Real pool ratings |

**Ratings.** Ratings are Elo fitted to all games at once (Bradley-Terry, the model behind Elo), so the order of the games does not matter. A draw counts as half a point. v1 is fixed at 1000 in the fast pool and `v1@2s` in the real pool. Each agent also counts 2 virtual draws against a 1000-rated player, so a new agent stays near the middle until it has played. On the dashboard, an Elo shown in grey with a `?` comes from fewer than 50 games.

**The league** (`league.py`):

| Opponent | What it is |
|---|---|
| deep | v1 with 4× the nodes |
| aggressive | Likes threats, contempt 40 |
| defensive | Likes covering, contempt −40 |
| sloppy | Plays its 2nd–4th best move 25% of the time, never a move that loses at once |
| blunder | The same, 50% of the time |
| shallow | Depth 2 |
| greedy, random | The course baselines |

On top of these come the oracle and the 3 current leaders. The trained agents are scored against this mix, not only against each other, so they learn to beat weaker and differently styled bots, as in the class tournament.

**Budget.** The fast pool uses 20,000 nodes per move, about 0.04 s, so many games fit in an hour. The tournament gives about 650,000 nodes on this machine. Only the realtime job shows whether a ranking holds at 2 s. Once a method has converged, you can raise `--nodes` (dashboard Options) to fine-tune closer to tournament conditions.

## Engine speed work (Nov 27)

Measured with `speed.py` (CPU time, same positions, depth 4, with training running in the background):

| Change | Effect | Kept |
|---|---|---|
| Evaluation cache (about 30–40% of leaf positions repeat within a search) | Same results, fewer evaluations | yes |
| Skipping the mover's threats in the evaluation (always none at a leaf) | Same results | yes |
| One-pass evaluation (differences computed directly, no feature lists) | Same score to 1e-14; **1.31× faster** with a trained model, 1.15× with v1's weights | yes |
| Cheap "captures first" ordering at the last ply | Faster with v1's weights, slower with a trained model | no |
| Killer moves | 10% more nodes to reach depth 5 (the history ordering already covers it) | no |
| Late move reductions (quiet moves after the 4th, from depth 3, searched 1 ply shallower first) | 47% fewer nodes to reach depth 5; **+16.5 Elo [+0.8, +32.3]** over 400 games at equal nodes (LOS 98%) | yes |

Move ordering was already close to ideal (the depth-5 tree is smaller than a perfectly ordered tree without transpositions), so the remaining gains came from evaluation speed and selective search.

## Measured on this machine (Nov 27)

| Measurement | Result |
|---|---|
| A game at 20k nodes | about 8 CPU-seconds; 30 cores ≈ 13,700 games per hour in total |
| SPSA, after making its steps continuous | about 900 pairs per hour (was 410) |
| Current agent vs greedy | 60–0 |
| Current agent vs itself | 84% draws |
| 4× the nodes (about 1 ply) | +21 Elo [+11, +31] |
| core_agent speed | default 449k nodes/s, all features 314k, with pattern table 243k (v1: 559k) |
| Depth-5 bench | median 82k nodes (a perfectly ordered tree: about 127k) |

## How long it takes (estimates from the measured speed, default settings)

| Job | Rate | Useful result after |
|---|---|---|
| spsa | about 1,000 pairs per hour | first trends after 3–5 h; settles around 10–20k pairs (10–20 h) |
| evolve | about 1.6 h per generation (5,800 games) | 6–8 generations for a clear trend (10–13 h); 20 generations ≈ 32 h |
| gradient | about 4 iterations per hour | 20–40 iterations (5–10 h) |
| realtime | about 70 min per round, then 3 h pause | one round per 4 h |
| arena | about 2,300 games per hour | a new checkpoint is rated to ±20 Elo after about 200 games |

A clearly better agent will probably take **one overnight run (10–14 h)**, and that is when to look and decide. A "very good" model, with all three methods settled and the winner confirmed on the real clock, needs about **24–36 h**. Code is due Tuesday Dec 1 at 12:59. Keep the last 12 hours for exporting, real-clock checks and the validator, with no new training.
