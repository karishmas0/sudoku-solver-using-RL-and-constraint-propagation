"""
Sudoku Hybrid Training
RL Agent + Constraint Solver
"""

from sudoku_env_hybrid import SudokuEnvHybrid
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import CheckpointCallback
import os
import glob

def mask_fn(env):
    return env.action_masks()

if __name__ == "__main__":
    print("="*70)
    print("🎮 SUDOKU HYBRID AI - RL + CONSTRAINT SOLVER 🎮")
    print("="*70)
    
    print("\n[1/5] Loading Hybrid Training Environment...")
    env = SudokuEnvHybrid(csv_path="sudoku-3m.csv", mode="train")
    
    print("[2/5] Applying Action Masking...")
    env = ActionMasker(env, mask_fn)
    
    print("[3/5] Initializing MaskablePPO Agent (HYBRID)...")
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path="./sudoku_models_hybrid/",
        name_prefix="sudoku_model_hybrid"
    )
    
    # Check for checkpoint
    checkpoint_files = glob.glob("./sudoku_models_hybrid/sudoku_model_hybrid_*.zip")
    if checkpoint_files:
        latest_checkpoint = max(checkpoint_files, key=os.path.getctime)
        print(f"[3/5] Loading checkpoint: {latest_checkpoint}")
        model = MaskablePPO.load(latest_checkpoint, env=env)
        print("✓ Model loaded! Resuming training...")
    else:
        print("[3/5] Creating NEW model (HYBRID)...")
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            batch_size=64,
            n_steps=2048,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            device="cpu"
        )
    
    print("\n[4/5] Starting Hybrid Training...")
    print("\n🧠 HYBRID REWARD SYSTEM:")
    print("  RL Agent Rewards:")
    print("    ⭐ Forced move (1 option):     +100")
    print("    ⭐ Limited options (2):         +50")
    print("    ✓  Some options:                +20")
    print("  Constraint Solver Bonus:")
    print("    🔧 Each forced move filled:     +50")
    print("    🧠 Can fill multiple per turn!")
    print("\nTraining 5 million steps with HYBRID approach...\n")
    
    try:
        model.learn(
            total_timesteps=5_000_000,
            callback=checkpoint_callback,
            log_interval=10,
            reset_num_timesteps=False
        )
        print("\n✓ Training completed successfully!")
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
    except Exception as e:
        print(f"\n✗ Training error: {e}")
    
    print("\n[5/5] Saving Final Model...")
    os.makedirs("./sudoku_models_hybrid", exist_ok=True)
    model.save("./sudoku_models_hybrid/sudoku_ai_hybrid_final")
    print("✓ Model saved to './sudoku_models_hybrid/sudoku_ai_hybrid_final'")
    
    print("\n" + "="*70)
    print("🎉 Hybrid Training Complete! Ready for testing.")
    print("="*70)
