"""The league: fixed opponents of different strengths and styles that every trained agent is
measured against, so that no method can win by learning the habits of a single opponent.

Some are weaker on purpose, to look like the bots of the rest of the class: a bot that plays
the 2nd-4th best move from time to time (never one that loses at once), a bot that only looks
2 plies ahead, greedy and random. Others are strong or have a style: deeper search, aggressive
(likes threats, dislikes draws), defensive (likes covering, accepts draws).

The oracle is the best agent so far with 5x the nodes (10 s per move in the real-time tests). It
is replaced by the new best agent from time to time (see jobs.py arena).
"""
import random

import db

CORE = "training/core_agent.py"

# id: (method, file, model, nodes multiplier, sampling weight as an opponent, description)
LEAGUE = {
    "v1": ("anchor", "training/versions/v1.py", {}, 1, 2.0, "the agent of Nov 27, fixed at 1000 Elo"),
    "deep": ("league", CORE, {}, 4, 1.0, "v1 with 4x the nodes (about one ply deeper)"),
    "aggressive": ("league", CORE, {"weights": {"threat_open": 16, "threat_cover": 9, "line_2": 1.5,
                                                "multi_threat": 25}, "style": {"contempt": 40}}, 1, 1.0,
                   "likes threats and dislikes draws"),
    "defensive": ("league", CORE, {"weights": {"visible": 3, "gobbled": 2, "pinned": -3, "threat_open": 12},
                                   "style": {"contempt": -40}}, 1, 1.0, "likes covering, happy to draw"),
    "sloppy": ("league", CORE, {"style": {"error_rate": 0.25, "seed": 1}}, 1, 1.5,
               "v1 that plays its 2nd-4th best move 25% of the time"),
    "blunder": ("league", CORE, {"style": {"error_rate": 0.5, "error_margin": 60, "seed": 2}}, 1, 1.0,
                "plays a worse move half the time (never one that loses at once)"),
    "shallow": ("league", CORE, {"style": {"max_depth": 2}}, 1, 1.0, "looks only 2 plies ahead"),
    "greedy": ("league", "agents/greedy_agent.py", {}, 1, 0.5, "the course's greedy baseline"),
    "random": ("league", "agents/random_agent.py", {}, 1, 0.25, "random moves"),
}
OPPONENT_WEIGHTS = {"oracle": 2.0, "leader": 1.5}   # the current oracle and each of the top leaders
TRAINED = ("spsa", "evolution", "gradient", "nn-spsa", "nn-grad")


def register(con, nodes):
    """Add the league to the fast pool (and the anchor to the real pool), once."""
    for id, (method, path, model, mult, _, note) in LEAGUE.items():
        if db.get_agent(con, id) is None:
            db.add_agent(con, id, method, path, model, nodes * mult, None, "fast",
                         status="anchor" if method == "anchor" else "league", note=note)
    if db.get_agent(con, "v1@2s") is None:
        db.add_agent(con, "v1@2s", "anchor", LEAGUE["v1"][1], {}, None, None, "real", parent="v1",
                     status="anchor", note="v1 on the real 2 s clock, fixed at 1000 Elo")


def oracle(con):
    """Return the current oracle of the fast pool, or None."""
    found = db.list_agents(con, "fast", ("oracle",))
    return found[-1] if found else None


def leaders(con, count=3, min_games=100, ratings=None):
    """Return the `count` best trained agents of the fast pool that have played enough games."""
    ratings = ratings if ratings is not None else db.ratings(con, "fast")
    trained = [a for a in db.list_agents(con, "fast", ("active", "kept")) if a["method"] in TRAINED]
    rated = [(ratings[a["id"]]["elo"], a) for a in trained
             if a["id"] in ratings and ratings[a["id"]]["games"] >= min_games]
    rated.sort(key=lambda item: -item[0])
    return [a for _, a in rated[:count]]


def opponents(con, ratings=None, exclude=()):
    """Return [(agent, sampling weight)]: the league, the oracle and the current leaders."""
    found = []
    for id, (_, _, _, _, weight, _) in LEAGUE.items():
        agent = db.get_agent(con, id)
        if agent and id not in exclude:
            found.append((agent, weight))
    current = oracle(con)
    if current and current["id"] not in exclude:
        found.append((current, OPPONENT_WEIGHTS["oracle"]))
    for agent in leaders(con, ratings=ratings):
        if agent["id"] not in exclude:
            found.append((agent, OPPONENT_WEIGHTS["leader"]))
    return found


def sample(opponent_list, rng):
    """Return one agent from [(agent, weight)], chosen in proportion to the weights."""
    total = sum(w for _, w in opponent_list)
    x = rng.random() * total
    for agent, w in opponent_list:
        x -= w
        if x <= 0:
            return agent
    return opponent_list[-1][0]
