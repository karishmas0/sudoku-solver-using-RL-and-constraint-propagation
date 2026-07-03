"""
Sudoku Constraint Solver
Uses logical techniques to find FORCED moves
"""

import numpy as np

class SudokuSolver:
    """
    Sudoku solver using constraint propagation and logical deduction
    """
    
    def __init__(self):
        pass
    
    def get_possibilities(self, board, row, col):
        """Get all possible numbers for a cell"""
        if board[row, col] != 0:
            return set()
        
        possible = set(range(1, 10))
        
        # Remove numbers in row
        possible -= set(board[row, :][board[row, :] != 0])
        
        # Remove numbers in column
        possible -= set(board[:, col][board[:, col] != 0])
        
        # Remove numbers in 3x3 box
        box_row_start = (row // 3) * 3
        box_col_start = (col // 3) * 3
        box = board[box_row_start:box_row_start+3, box_col_start:box_col_start+3]
        possible -= set(box[box != 0])
        
        return possible
    
    def find_naked_singles(self, board):
        """
        Find cells with only 1 possibility (NAKED SINGLES)
        These are FORCED moves - must be filled
        
        Returns: list of (row, col, number) tuples
        """
        forced_moves = []
        
        for i in range(9):
            for j in range(9):
                if board[i, j] == 0:
                    possibilities = self.get_possibilities(board, i, j)
                    if len(possibilities) == 1:
                        # Forced move found!
                        num = list(possibilities)[0]
                        forced_moves.append((i, j, num))
        
        return forced_moves
    
    def find_hidden_singles(self, board):
        """
        Find numbers that can ONLY go in one place in a row/column/box
        These are also FORCED moves
        
        Returns: list of (row, col, number) tuples
        """
        forced_moves = []
        
        # Check rows
        for row in range(9):
            for num in range(1, 10):
                if num not in board[row, :]:
                    # num is not in this row, find where it CAN go
                    possible_cols = []
                    for col in range(9):
                        if board[row, col] == 0:
                            if self.get_possibilities(board, row, col).__contains__(num):
                                possible_cols.append(col)
                    
                    # If only 1 place for this number in row, it's forced!
                    if len(possible_cols) == 1:
                        col = possible_cols[0]
                        if (row, col, num) not in forced_moves:
                            forced_moves.append((row, col, num))
        
        # Check columns
        for col in range(9):
            for num in range(1, 10):
                if num not in board[:, col]:
                    possible_rows = []
                    for row in range(9):
                        if board[row, col] == 0:
                            if self.get_possibilities(board, row, col).__contains__(num):
                                possible_rows.append(row)
                    
                    if len(possible_rows) == 1:
                        row = possible_rows[0]
                        if (row, col, num) not in forced_moves:
                            forced_moves.append((row, col, num))
        
        # Check 3x3 boxes
        for box_row in range(3):
            for box_col in range(3):
                for num in range(1, 10):
                    box_start_row = box_row * 3
                    box_start_col = box_col * 3
                    box = board[box_start_row:box_start_row+3, box_start_col:box_start_col+3]
                    
                    if num not in box:
                        possible_cells = []
                        for i in range(3):
                            for j in range(3):
                                row = box_start_row + i
                                col = box_start_col + j
                                if board[row, col] == 0:
                                    if self.get_possibilities(board, row, col).__contains__(num):
                                        possible_cells.append((row, col))
                        
                        if len(possible_cells) == 1:
                            row, col = possible_cells[0]
                            if (row, col, num) not in forced_moves:
                                forced_moves.append((row, col, num))
        
        return forced_moves
    
    def get_all_forced_moves(self, board):
        """
        Get ALL forced moves (combining multiple techniques)
        
        Returns: list of (row, col, number) tuples
        """
        forced = []
        
        # Naked singles
        forced.extend(self.find_naked_singles(board))
        
        # Hidden singles
        forced.extend(self.find_hidden_singles(board))
        
        # Remove duplicates
        forced = list(set(forced))
        
        return forced
    
    def solve_with_constraints(self, board, max_iterations=100):
        """
        Solve puzzle using only constraint propagation
        (for comparison/help)
        
        Returns: solved board (or partially solved if stuck)
        """
        board = np.copy(board)
        iteration = 0
        
        while iteration < max_iterations:
            forced_moves = self.get_all_forced_moves(board)
            
            if not forced_moves:
                # No more forced moves
                break
            
            # Apply all forced moves
            for row, col, num in forced_moves:
                if board[row, col] == 0:
                    board[row, col] = num
            
            iteration += 1
        
        return board
