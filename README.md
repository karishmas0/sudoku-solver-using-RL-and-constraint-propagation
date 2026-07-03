# Sudoku Solver using RL and Constraint Propagation

A Sudoku-solving agent that combines **reinforcement learning** (MaskablePPO) with a **constraint-propagation solver**. The RL agent only decides moves where genuine choice exists; every forced move (naked singles, hidden singles) is filled automatically by the solver, and any guess that leads to a dead end is backtracked automatically.

## How it works

Each step of the environment:

1. **Constraint solver first** — before and after every RL move, `SudokuSolver` scans the board for forced moves:
   - *Naked singles*: a cell with exactly one legal candidate.
   - *Hidden singles*: a number that can only go in one cell within a row/column/box.
   
   All forced moves are applied immediately, for free.
2. **RL agent decides the rest** — `MaskablePPO` picks a (cell, number) action only among cells that still have more than one legal candidate, using an action mask so illegal moves are never sampled.
3. **Backtracking on contradiction** — whenever a placement has more than one legal candidate at the time it's made, the board state is pushed onto a choice stack. If a later move creates a cell with zero legal candidates, the environment automatically pops back to the most recent ambiguous guess and tries the next candidate — no manual restart needed.

### Reward shaping

| Event | Reward |
|---|---|
| RL move was a forced move (1 candidate) | +100 |
| RL move had 2 candidates | +50 |
| RL move had 3+ candidates | +20 |
| Each cell the constraint solver fills afterward | +50 |
| Puzzle solved | +500 |
| Invalid move / repeated mistake | -50 |
| Mistake limit exceeded / unsolvable position | -100 |

## Project structure

```
sudoku_ai/sudoku_hybrid/
  sudoku_env_hybrid.py     # Gymnasium environment: hybrid RL + solver + backtracking
  sudoku_solver.py         # Constraint-propagation solver (naked/hidden singles)
  train_hybrid.py          # Trains MaskablePPO, checkpoints every 50k steps
  test_hybrid.py           # Quick qualitative test on a handful of puzzles
  evaluate_test_set.py     # Full test-set evaluation, resumable, progress-tracked
  sudoku_models_hybrid/    # Saved checkpoints (final model + latest checkpoint)
```

`sudoku-3m.csv` (the [3-million Sudoku puzzles dataset](https://www.kaggle.com/datasets/informoney/4-million-sudoku-puzzles-easytohard)) is used with an 80/20 train/test split. It isn't included in this repo — download it separately and place it in `sudoku_ai/sudoku_hybrid/`.

## Results

Full test-set evaluation (`evaluate_test_set.py`) is ongoing using the checkpoint at 7.35M training steps:

- **470,000 / 800,000** test puzzles evaluated so far
- **100%** solved so far (470,000 / 470,000)

Progress is saved incrementally to `eval_progress.json` so the run can be safely resumed if interrupted.

## Usage

```bash
cd sudoku_ai/sudoku_hybrid

# Train (resumes automatically from the latest checkpoint if one exists)
python train_hybrid.py

# Quick qualitative test on 5 puzzles
python test_hybrid.py

# Full test-set evaluation (resumable)
python evaluate_test_set.py --checkpoint ./sudoku_models_hybrid/sudoku_model_hybrid_7350000_steps.zip
```

### Dependencies

- `gymnasium`
- `numpy`, `pandas`
- `stable-baselines3`
- `sb3-contrib` (for `MaskablePPO` and action masking)
- `torch`
