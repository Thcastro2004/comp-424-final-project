"""Student agent: edit ONLY this file."""

from agents.agent import Agent
from store import register_agent
from helpers import (
    get_valid_moves, execute_move, check_winner,
    copy_state, top_view, LINES
)
import constants
import time


class SearchTimeout(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.margin = 0.3
        self.win_score = 1000000

        self.transposition_table = {}
        self.max_table_size = 100000
        self.EXACT = 0
        self.LOWERBOUND = 1
        self.UPPERBOUND = 2

        self.nodes_searched = 0
        self.table_hits = 0
        self.table_cutoffs = 0
        self.completed_depth = 0

    def simulate_move(self, board, reserves, player, move):

        new_board, new_reserves = copy_state(board, reserves)
        execute_move(new_board, new_reserves, player, move)

        return new_board, new_reserves

    def state_key(self, board, reserves, current_player, ply):

        return (
            board.tobytes(),
            reserves.tobytes() if hasattr(reserves, "tobytes")
            else tuple(tuple(row) for row in reserves),
            current_player,
            ply
        )


    def evaluate(self, board, player, opponent):

        owners, sizes = top_view(board)
        score = 0

        line_weights = [0] + [
            10 ** (i - 1)
            for i in range(constants.WIN_LENGTH + 1)
        ]

        # Additional heuristic weights
        size_weights = [0, 0.5, 1.0]
        covered_weight = 0.5
        deeply_covered_weight = 0.2
        mixed_line_weight = 0.25

        # 1. Evaluate potential winning lines
        for line in LINES[constants.WIN_LENGTH]:

            cells = [owners[r, c] for r, c in line]

            if constants.OBSTACLE in cells:
                continue

            player_count = cells.count(player)
            opponent_count = cells.count(opponent)

            # Uncontested lines
            if opponent_count == 0:
                score += line_weights[player_count]

            if player_count == 0:
                score -= line_weights[opponent_count]

            # Mixed lines
            if player_count > 0 and opponent_count > 0:

                player_blocked = any(
                    owners[r, c] == opponent
                    and sizes[r, c] == constants.LARGE
                    for r, c in line
                )

                opponent_blocked = any(
                    owners[r, c] == player
                    and sizes[r, c] == constants.LARGE
                    for r, c in line
                )

                if not player_blocked:
                    score += (
                        mixed_line_weight
                        * line_weights[player_count]
                    )

                if not opponent_blocked:
                    score -= (
                        mixed_line_weight
                        * line_weights[opponent_count]
                    )

        # 2. Evaluate visible board control
        player_pieces = int((owners == player).sum())
        opponent_pieces = int((owners == opponent).sum())

        score += 2 * (player_pieces - opponent_pieces)

        # 3. Evaluate piece sizes and underlying layers
        for r in range(constants.BOARD_SIZE):
            for c in range(constants.BOARD_SIZE):

                owner = owners[r, c]
                top_size = sizes[r, c]

                if owner == constants.OBSTACLE:
                    continue

                if owner == constants.EMPTY:
                    continue

                # Reward larger visible pieces
                if owner == player:
                    score += size_weights[top_size]

                elif owner == opponent:
                    score -= size_weights[top_size]

                # Examine covered pieces, largest first
                covered_count = 0

                for size in range(top_size - 1, -1, -1):

                    hidden_owner = board[r, c, size]

                    if hidden_owner == constants.EMPTY:
                        continue

                    covered_count += 1

                    if covered_count == 1:
                        weight = covered_weight
                    else:
                        weight = deeply_covered_weight

                    if hidden_owner == player:
                        score += weight

                    elif hidden_owner == opponent:
                        score -= weight

        return score


    def check_time(self, deadline):

        if time.perf_counter() >= deadline:
            raise SearchTimeout


    def store_entry(self, key, depth, score, flag, best_move):
        existing = self.transposition_table.get(key)

        if existing is not None:
            if existing[0] > depth:
                return
            if (existing[0] == depth
                    and existing[2] == self.EXACT
                    and flag != self.EXACT):
                return
        elif len(self.transposition_table) >= self.max_table_size:
            return

        self.transposition_table[key] = (
            depth, score, flag, best_move
        )

    def minimax(self, board, reserves, depth, alpha, beta,
                current_player, player, opponent, deadline,
                ply):

        self.check_time(deadline)

        self.nodes_searched += 1

        # 1. Check terminal states
        winner = check_winner(board, 3 - current_player)

        if winner == player:
            return self.win_score - ply

        if winner == opponent:
            return -self.win_score + ply

        # 2. Generate the transposition table key
        key = self.state_key(
            board, reserves, current_player, ply
        )

        cached_move = None

        # 3. Look for an existing entry
        entry = self.transposition_table.get(key)

        if entry is not None:
            self.table_hits += 1

            stored_depth, stored_score, flag, cached_move = entry

            if stored_depth == depth:

                if flag == self.EXACT:
                    self.table_cutoffs += 1
                    return stored_score

                elif flag == self.LOWERBOUND:
                    alpha = max(alpha, stored_score)

                elif flag == self.UPPERBOUND:
                    beta = min(beta, stored_score)

                if alpha >= beta:
                    self.table_cutoffs += 1
                    return stored_score

        # Save the search window before exploring children
        alpha_original = alpha
        beta_original = beta

        # 4. Generate legal moves
        moves = get_valid_moves(
            board, reserves, current_player
        )

        # Handle positions without legal moves
        if not moves:

            if constants.ALLOW_MOVES:

                if current_player == player:
                    return -self.win_score + ply

                return self.win_score - ply

            if not get_valid_moves(
                board, reserves, 3 - current_player
            ):
                return 0

            if depth == 0:
                return self.evaluate(board, player, opponent)

            return self.minimax(
                board, reserves, depth - 1,
                alpha, beta, 3 - current_player,
                player, opponent, deadline, ply + 1
            )

        # 5. Evaluate leaf nodes
        if depth == 0:

            score = self.evaluate(board, player, opponent)

            self.store_entry(
                key, depth, score, self.EXACT, None
            )

            return score

        # 6. Move ordering using the cached best move
        if cached_move is not None and cached_move in moves:

            moves.remove(cached_move)
            moves.insert(0, cached_move)

        best_move = None

        # 7. MAX node
        if current_player == player:

            best_score = float("-inf")

            for move in moves:

                self.check_time(deadline)

                new_board, new_reserves = self.simulate_move(
                    board, reserves, current_player, move
                )

                score = self.minimax(
                    new_board, new_reserves, depth - 1,
                    alpha, beta, opponent,
                    player, opponent, deadline, ply + 1
                )

                if score > best_score:
                    best_score = score
                    best_move = move

                alpha = max(alpha, best_score)

                if alpha >= beta:
                    break

        # 8. MIN node
        else:

            best_score = float("inf")

            for move in moves:

                self.check_time(deadline)

                new_board, new_reserves = self.simulate_move(
                    board, reserves, current_player, move
                )

                score = self.minimax(
                    new_board, new_reserves, depth - 1,
                    alpha, beta, player,
                    player, opponent, deadline, ply + 1
                )

                if score < best_score:
                    best_score = score
                    best_move = move

                beta = min(beta, best_score)

                if alpha >= beta:
                    break

        # 9. Determine the type of score obtained
        if best_score <= alpha_original:
            flag = self.UPPERBOUND

        elif best_score >= beta_original:
            flag = self.LOWERBOUND

        else:
            flag = self.EXACT

        # 10. Store the result for future searches
        self.store_entry(
            key, depth, best_score, flag, best_move
        )

        return best_score


    def step(self, board, reserves, player, opponent):

        start = time.perf_counter()
        deadline = (
            start + constants.STEP_TIME_LIMIT - self.margin
        )

        self.transposition_table.clear()
        self.nodes_searched = 0
        self.table_hits = 0
        self.table_cutoffs = 0
        self.completed_depth = 0

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        best_move = moves[0]
        candidates = []

        # Initial evaluation and move ordering.
        try:

            for move in moves:

                self.check_time(deadline)

                new_board, new_reserves = self.simulate_move(
                    board, reserves, player, move
                )

                winner = check_winner(new_board, player)

                if winner == player:
                    self.completed_depth = 1
                    return move

                if winner == opponent:
                    continue

                score = self.evaluate(
                    new_board, player, opponent
                )

                candidates.append(
                    (score, move, new_board, new_reserves)
                )

        except SearchTimeout:
            if candidates:
                return max(candidates, key=lambda candidate: candidate[0])[1]
            return best_move

        if not candidates:
            return best_move

        candidates.sort(key=lambda candidate: candidate[0],
                        reverse=True)

        best_move = candidates[0][1]

        self.completed_depth = 1

        # The initial heuristic search already covered depth 1.
        depth = 2

        # Iterative deepening.
        while time.perf_counter() < deadline:

            iteration_best_score = float("-inf")
            iteration_best_move = best_move

            alpha = float("-inf")
            beta = float("inf")

            new_candidates = []

            try:

                for _, move, new_board, new_reserves in candidates:

                    self.check_time(deadline)

                    score = self.minimax(
                        new_board, new_reserves, depth - 1,
                        alpha, beta, opponent,
                        player, opponent, deadline, 1
                    )

                    new_candidates.append(
                        (score, move, new_board, new_reserves)
                    )

                    if score > iteration_best_score:
                        iteration_best_score = score
                        iteration_best_move = move

                    alpha = max(alpha, iteration_best_score)

            except SearchTimeout:
                break

            best_move = iteration_best_move
            self.completed_depth = depth

            # Win
            if iteration_best_score >= self.win_score - depth:
                break

            # Prioritize promising moves in the next iteration.
            candidates = sorted(
                new_candidates,
                key=lambda candidate: candidate[0],
                reverse=True
            )

            depth += 1

        return best_move
