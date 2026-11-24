"""Student agent: edit ONLY this file."""
from tkinter import constants

from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.margin = 0.3

    def simulate_move(self, board, reserves, player, move):

        new_board, new_reserves = copy_state(board, reserves)
        execute_move(new_board, new_reserves, player, move)

        return new_board, new_reserves

    def evaluate(self, board, player, opponent):

        owners, sizes = top_view(board)
        score = 0

        line_weights = [0] + [10 ** (i - 1) for i in range(WIN_LENGTH + 1)]

        for line in LINES[WIN_LENGTH]:
            cells = [owners[r, c] for r, c in line]

            if OBSTACLE in cells:
                continue

            player_count = cells.count(player)
            opponent_count = cells.count(opponent)

            if opponent_count ==0:
                score += line_weights[player_count]

            if player_count == 0:
                score -= line_weights[opponent_count]

        player_pieces = int((owners == player).sum())
        opponent_pieces = int((owners == opponent).sum())

        score += 2 * (player_pieces - opponent_pieces)

        return score

    def opponent_can_win(self, board, reserves, opponent, deadline):

        opponent_moves = get_valid_moves(board, reserves, opponent)

        for move in opponent_moves:

            if time.perf_counter() >= deadline:
                return None

            new_board, _ = self.simulate_move(board, reserves, opponent, move)

            if check_winner(new_board, opponent) == opponent:
                return True

        return False

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        deadline =  start + STEP_TIME_LIMIT - self.margin

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        fallback = moves[0]
        candidates = []

        for move in moves:

            if time.perf_counter() >= deadline:
                break

            new_board, new_reserves = self.simulate_move(board, reserves, player, move)

            winner = check_winner(new_board, player)

            if winner == player:
                return move

            if winner == opponent:
                continue

            score = self.evaluate(new_board, player, opponent)

            candidates.append((score, move, new_board, new_reserves))

        if not candidates:
            return fallback

        candidates.sort(key=lambda candidate: candidate[0], reverse=True)

        fallback = candidates[0][1]

        for score, move, new_board, new_reserves in candidates:

            if time.perf_counter() >= deadline: 
                break

            opponent_wins = self.opponent_can_win(new_board, new_reserves, opponent, deadline)

            if opponent_wins is None:
                break

            if not opponent_wins:
                return move

        return fallback    


        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
