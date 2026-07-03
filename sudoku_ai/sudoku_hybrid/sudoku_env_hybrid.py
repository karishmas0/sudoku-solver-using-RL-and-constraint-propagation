"""
Hybrid Sudoku Environment
Combines RL Agent + Constraint Solver
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import pandas as pd
from sudoku_solver import SudokuSolver

class SudokuEnvHybrid(gym.Env):
    """
    Sudoku Environment with HYBRID approach:
    - Constraint solver finds forced moves (applies automatically)
    - RL agent makes choices when multiple options exist
    - Together they solve much better!
    """
    
    def __init__(self, csv_path="sudoku-3m.csv", mode="train", verbose=True):
        super().__init__()
        self.observation_space = spaces.Box(low=0, high=9, shape=(9, 9), dtype=np.int32)
        self.action_space = spaces.Discrete(729)
        self.mistake_limit = 10
        self.mode = mode
        self.verbose = verbose
        self.solver = SudokuSolver()  # Constraint solver
        
        print(f"Loading {mode} dataset (HYBRID)...")
        try:
            full_df = pd.read_csv(csv_path)
            split_idx = int(0.8 * len(full_df))
            
            if self.mode == "train":
                self.dataset = full_df.iloc[:split_idx]
            else:
                self.dataset = full_df.iloc[split_idx:]
                
            self.total_puzzles = len(self.dataset)
            self.puzzle_col = self.dataset.columns[0]
            print(f"✓ Success! {self.total_puzzles} puzzles loaded for {mode}.")
        except Exception as e:
            print(f"✗ Error: {e}")
            self.total_puzzles = 0

    def _string_to_board(self, puzzle_string):
        """Convert puzzle string to 9x9 board"""
        puzzle_string = str(puzzle_string).zfill(81)
        board_array = [int(char) for char in puzzle_string]
        return np.array(board_array, dtype=np.int32).reshape(9, 9)

    def _is_valid_move(self, board, row, col, number):
        """Check if move is valid"""
        if board[row, col] != 0:
            return False
        
        if number in board[row, :]:
            return False
        
        if number in board[:, col]:
            return False
        
        box_row_start = (row // 3) * 3
        box_col_start = (col // 3) * 3
        box = board[box_row_start:box_row_start+3, box_col_start:box_col_start+3]
        if number in box:
            return False
        
        return True

    def _has_contradiction(self):
        """True if some empty cell has zero legal candidates (dead end)."""
        if np.sum(self.board != 0) == 81:
            return False
        for row in range(9):
            for col in range(9):
                if self.board[row, col] == 0:
                    if len(self.solver.get_possibilities(self.board, row, col)) == 0:
                        return True
        return False

    def _backtrack(self):
        """
        Undo the most recent ambiguous guess (and everything it cascaded into)
        and try the next untried candidate for that cell. If that choice point
        has no candidates left, discard it and back up to the previous one.

        Returns True once a new candidate has been placed and propagated,
        False if every choice point has been exhausted (puzzle unsolvable
        from this position - shouldn't happen on well-formed puzzles).
        """
        while self.choice_stack:
            frame = self.choice_stack[-1]
            self.board = np.copy(frame["board_snapshot"])

            possibilities = self.solver.get_possibilities(self.board, frame["row"], frame["col"])
            remaining = possibilities - frame["tried"]

            if remaining:
                next_num = min(remaining)
                frame["tried"].add(next_num)
                self.board[frame["row"], frame["col"]] = next_num
                self._apply_constraint_solver()
                return True

            self.choice_stack.pop()

        return False

    def _resolve_contradictions(self, max_backtracks=5000):
        """Keep backtracking until the board is contradiction-free (or we give up)."""
        attempts = 0
        while self._has_contradiction():
            attempts += 1
            if attempts > max_backtracks or not self._backtrack():
                return False
        return True

    def _apply_constraint_solver(self):
        """
        HYBRID MAGIC: Apply constraint solver to fill forced moves automatically
        This dramatically improves solving!
        
        Returns: number of cells filled by solver
        """
        cells_filled_before = np.sum(self.board != 0)
        
        # Get all forced moves from constraint solver
        forced_moves = self.solver.get_all_forced_moves(self.board)
        
        # Apply them
        for row, col, num in forced_moves:
            if self.board[row, col] == 0:  # Double check it's empty
                self.board[row, col] = num
        
        cells_filled_after = np.sum(self.board != 0)
        cells_filled = cells_filled_after - cells_filled_before
        
        return cells_filled

    def reset(self, seed=None, options=None):
        """Reset environment"""
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        puzzle_index = options.get("puzzle_index") if options else None

        if self.total_puzzles == 0:
            puzzle_string = "004300209005009001070060043006002087190007400050083000600000105003508690042910300"
        elif puzzle_index is not None:
            puzzle_string = str(self.dataset.iloc[puzzle_index][self.puzzle_col])
        else:
            idx = random.randint(0, self.total_puzzles - 1)
            puzzle_string = str(self.dataset.iloc[idx][self.puzzle_col])
        
        self.start_board = self._string_to_board(puzzle_string)
        self.board = np.copy(self.start_board)
        self.mistakes = 0
        self.choice_stack = []

        # ===== HYBRID APPROACH =====
        # Apply constraint solver at START to solve easy cells
        initial_filled = np.sum(self.board != 0)
        solver_filled = self._apply_constraint_solver()
        
        if solver_filled > 0 and self.verbose:
            print(f"  Constraint solver filled {solver_filled} cells at start")
        
        return self.board.copy(), {}

    def step(self, action):
        """Execute action with hybrid approach"""
        cell_index = action // 9
        num_action = action % 9
        row, col = cell_index // 9, cell_index % 9
        number = num_action + 1
        


        if self.board[row, col] != 0:
            self.mistakes += 1
            
            if self.mistakes >= self.mistake_limit:
                return self.board.copy(), -100, True, False, {
                    "msg": f"GAME OVER! Tried to fill already-filled cell!"
                }
            
            return self.board.copy(), -50, False, False, {
                "msg": f"Mistake! Cell already filled. Lives left: {self.mistake_limit - self.mistakes}"
            }
        
        
        if cell_index < 0 or cell_index >= 81:
            return self.board.copy(), -50, True, False, {"msg": "Invalid cell index!"}
        
        # Check valid move
        if not self._is_valid_move(self.board, row, col, number):
            self.mistakes += 1
            
            if self.board[row, col] != 0:
                reason = "Cell already filled"
            elif number in self.board[row, :]:
                reason = "Number already in row"
            elif number in self.board[:, col]:
                reason = "Number already in column"
            else:
                reason = "Number already in 3x3 box"
            
            if self.mistakes >= self.mistake_limit:
                return self.board.copy(), -100, True, False, {
                    "msg": f"GAME OVER! Mistakes limit exceeded."
                }
            
            return self.board.copy(), -50, False, False, {
                "msg": f"Mistake! Lives left: {self.mistake_limit - self.mistakes}"
            }
        
        # Reward based on logical value (candidate count BEFORE placing)
        possibilities_before = self.solver.get_possibilities(self.board, row, col)
        num_possibilities = len(possibilities_before)

        # If this cell had more than one legal candidate, it's a guess -
        # remember the pre-guess board so we can backtrack if it turns
        # out to be wrong.
        if num_possibilities > 1:
            self.choice_stack.append({
                "board_snapshot": np.copy(self.board),
                "row": row,
                "col": col,
                "tried": {number},
            })

        # Valid move - place number
        self.board[row, col] = number

        # ===== HYBRID MAGIC =====
        # After RL makes a move, apply constraint solver
        # This fills all forced moves automatically!
        solver_cells = self._apply_constraint_solver()

        # ===== BACKTRACKING =====
        # A guess can silently create a dead end elsewhere on the board.
        # Detect and repair that before handing control back to the agent.
        if not self._resolve_contradictions():
            return self.board.copy(), -100, True, False, {
                "msg": "UNSOLVABLE! No legal completion exists for this puzzle."
            }
        if num_possibilities == 1:
            move_reward = 100  # Forced move
        elif num_possibilities == 2:
            move_reward = 50   # Limited options
        else:
            move_reward = 20   # Some options

        # BONUS: Reward for solver filling cells!
        solver_bonus = solver_cells * 50  # Each forced move = +50
        total_reward = move_reward + solver_bonus

        # Check victory
        if np.sum(self.board != 0) == 81:
            return self.board.copy(), 500, True, False, {"msg": "🎉 VICTORY! Puzzle Solved!"}

        return self.board.copy(), total_reward, False, False, {"msg": f"✓ Valid + {solver_cells} forced moves!"}

    def action_masks(self):
        """
        Generate valid action masks with STRICT checking
        CRITICAL: Ensure no filled cells are masked!
        """
        flat_board = self.board.flatten()
        mask = np.zeros(729, dtype=bool)
    
        # STRICT: Only allow actions for EMPTY cells
        for cell_idx in range(81):
            # CRITICAL CHECK: Cell MUST be empty (value == 0)
            if flat_board[cell_idx] == 0:
                row, col = cell_idx // 9, cell_idx % 9
            
                # Get possibilities using constraint solver
                possibilities = self.solver.get_possibilities(self.board, row, col)
            
                # ONLY mask if cell is truly empty and has possibilities
                if len(possibilities) > 0:
                    for num in possibilities:
                        action_idx = cell_idx * 9 + (num - 1)
                        # Double-check: never mask if cell is filled!
                        if self.board[row, col] == 0:
                            mask[action_idx] = True
            else:
                # Cell is FILLED - NEVER mask any action for it!
                # This ensures no moves can be made for filled cells
                pass
    
        return mask

    def render(self, mode='human'):
        """Pretty print board"""
        if mode == 'human':
            print("\n" + "="*25)
            for i in range(9):
                if i % 3 == 0 and i != 0:
                    print("-" * 25)
                row_str = ""
                for j in range(9):
                    if j % 3 == 0 and j != 0:
                        row_str += "| "
                    num = self.board[i, j]
                    row_str += f"{num if num != 0 else '.'} "
                print(row_str)
            print("="*25 + "\n")
