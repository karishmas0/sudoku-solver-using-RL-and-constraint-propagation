"""
Full test-set evaluation for the Hybrid Sudoku AI.

Iterates over every puzzle in the test split (not a random sample) exactly
once, and reports how many the model actually solves. Saves progress
periodically so a long run can be resumed if interrupted.
"""

import argparse
import json
import os
import time

from sudoku_env_hybrid import SudokuEnvHybrid
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker


def mask_fn(env):
    return env.action_masks()


def run_one_puzzle(env, model, puzzle_index, max_steps):
    obs, info = env.reset(options={"puzzle_index": puzzle_index})

    # The constraint solver can occasionally finish an easy puzzle entirely
    # during reset(), before the agent takes a single step. Gym's reset()
    # has no way to signal "already done", so check for it explicitly.
    if (obs != 0).all():
        return True, 0

    done = False
    steps = 0

    while not done and steps < max_steps:
        steps += 1
        action_masks = env.action_masks()
        action, _ = model.predict(obs, action_masks=action_masks, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    return "VICTORY" in info.get("msg", ""), steps


def load_progress(progress_path, checkpoint, total_puzzles):
    if not os.path.exists(progress_path):
        return {"checkpoint": checkpoint, "total": total_puzzles, "completed": 0, "solved": 0, "elapsed": 0.0}

    with open(progress_path, "r") as f:
        progress = json.load(f)

    if progress.get("checkpoint") != checkpoint or progress.get("total") != total_puzzles:
        print("Progress file doesn't match this checkpoint/dataset size - starting fresh.")
        return {"checkpoint": checkpoint, "total": total_puzzles, "completed": 0, "solved": 0, "elapsed": 0.0}

    return progress


def save_progress(progress_path, progress):
    tmp_path = progress_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(progress, f, indent=2)
    os.replace(tmp_path, progress_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate hybrid Sudoku model over the full test dataset")
    parser.add_argument("--csv-path", default="sudoku-3m.csv")
    parser.add_argument("--checkpoint", default="./sudoku_models_hybrid/sudoku_model_hybrid_7350000_steps.zip")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--num-puzzles", type=int, default=None, help="Limit to first N test puzzles (default: all)")
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--progress-file", default="eval_progress.json")
    parser.add_argument("--log-every", type=int, default=1000)
    args = parser.parse_args()

    env = SudokuEnvHybrid(csv_path=args.csv_path, mode="test", verbose=False)
    env = ActionMasker(env, mask_fn)

    model = MaskablePPO.load(args.checkpoint)

    total_puzzles = env.unwrapped.total_puzzles
    if args.num_puzzles is not None:
        total_puzzles = min(total_puzzles, args.num_puzzles)

    progress = load_progress(args.progress_file, args.checkpoint, total_puzzles)
    start_index = progress["completed"]

    if start_index >= total_puzzles:
        print(f"Already completed all {total_puzzles} puzzles per {args.progress_file}.")
        print(f"Solved: {progress['solved']}/{progress['completed']} "
              f"({progress['solved'] / progress['completed'] * 100:.2f}%)")
        return

    print(f"Evaluating {total_puzzles} test puzzles (resuming from index {start_index}) "
          f"using checkpoint {args.checkpoint}")

    run_start = time.time()
    try:
        for idx in range(start_index, total_puzzles):
            solved, steps = run_one_puzzle(env, model, idx, args.max_steps)

            progress["completed"] += 1
            if solved:
                progress["solved"] += 1

            if progress["completed"] % args.log_every == 0:
                elapsed_total = progress["elapsed"] + (time.time() - run_start)
                rate = progress["completed"] / elapsed_total if elapsed_total > 0 else 0
                remaining = (total_puzzles - progress["completed"]) / rate if rate > 0 else float("inf")
                pct = progress["solved"] / progress["completed"] * 100
                print(f"[{progress['completed']}/{total_puzzles}] "
                      f"solved={progress['solved']} ({pct:.2f}%) "
                      f"rate={rate:.1f} puzzles/s ETA={remaining / 3600:.2f}h")

            if progress["completed"] % args.save_every == 0:
                progress["elapsed"] += time.time() - run_start
                run_start = time.time()
                save_progress(args.progress_file, progress)
    finally:
        progress["elapsed"] += time.time() - run_start
        save_progress(args.progress_file, progress)

    pct = progress["solved"] / progress["completed"] * 100
    print("\n" + "=" * 70)
    print("FINAL RESULT")
    print(f"Puzzles tested: {progress['completed']}")
    print(f"Puzzles solved: {progress['solved']}")
    print(f"Success rate: {pct:.2f}%")
    print(f"Total time: {progress['elapsed'] / 3600:.2f}h")
    print("=" * 70)


if __name__ == "__main__":
    main()
