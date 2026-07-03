"""
Test Hybrid Sudoku AI
"""

from sudoku_env_hybrid import SudokuEnvHybrid
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

def mask_fn(env):
    return env.action_masks()

def test_single_puzzle(model, env, max_steps=100, verbose=True):
    """Test model on a single puzzle"""
    obs, info = env.reset()
    
    if verbose:
        print("\n" + "="*50)
        print("STARTING PUZZLE:")
        env.render()
    
    done = False
    total_reward = 0
    step = 0
    mistakes = 0
    
    while not done and step < max_steps:
        step += 1
        
        action_masks = env.action_masks()
        action, _states = model.predict(obs, action_masks=action_masks, deterministic=True)
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        
        if "Mistake" in info.get('msg', ''):
            mistakes += 1
        
        if verbose:
            cell_idx = action // 9
            num_idx = action % 9
            row, col = cell_idx // 9, cell_idx % 9
            number = num_idx + 1
            print(f"Step {step}: Placed {number} at ({row}, {col}) | {info.get('msg', '')} | Reward: {reward:+.0f}")
    
    if verbose:
        print("\n" + "="*50)
        print("FINAL BOARD:")
        env.render()
        print(f"Steps: {step} | Total Reward: {total_reward:.0f} | Mistakes: {mistakes}")
        if done and "VICTORY" in info.get('msg', ''):
            print("✓✓✓ PUZZLE SOLVED! ✓✓✓")
        else:
            print("✗ Puzzle not solved")
        print("="*50 + "\n")
    
    return {
        "steps": step,
        "reward": total_reward,
        "mistakes": mistakes,
        "solved": "VICTORY" in info.get('msg', ''),
        "message": info.get('msg', 'Unknown')
    }

if __name__ == "__main__":
    print("="*70)
    print("🎮 TESTING HYBRID SUDOKU AI 🎮")
    print("RL Agent + Constraint Solver")
    print("="*70)
    
    print("\n[1/4] Loading Hybrid Test Environment...")
    env = SudokuEnvHybrid(csv_path="sudoku-3m.csv", mode="test")
    env = ActionMasker(env, mask_fn)
    print("✓ Test environment ready")
    
    print("\n[2/4] Loading Hybrid Model...")
    try:
        model = MaskablePPO.load("./sudoku_models_hybrid/sudoku_ai_hybrid_final")
        print("✓ Hybrid model loaded successfully")
    except FileNotFoundError:
        print("✗ Model not found! Run train_hybrid.py first")
        exit(1)
    
    print("\n[3/4] Testing on Puzzles...")
    num_test_puzzles = 5
    results = []
    
    for puzzle_num in range(num_test_puzzles):
        print(f"\n📝 Testing Puzzle {puzzle_num + 1}/{num_test_puzzles}")
        print("-" * 50)
        result = test_single_puzzle(model, env, max_steps=100, verbose=True)
        results.append(result)
    
    print("\n[4/4] TEST SUMMARY - HYBRID APPROACH")
    print("="*70)
    print(f"Total puzzles tested: {len(results)}")
    print(f"✓ Puzzles SOLVED: {sum(1 for r in results if r['solved'])}")
    print(f"📊 Success rate: {sum(1 for r in results if r['solved']) / len(results) * 100:.1f}%")
    print(f"📈 Average steps: {sum(r['steps'] for r in results) / len(results):.1f}")
    print(f"💰 Average reward: {sum(r['reward'] for r in results) / len(results):.1f}")
    print(f"❌ Average mistakes: {sum(r['mistakes'] for r in results) / len(results):.1f}")
    print("="*70)
    
    print("\nDetailed Results:")
    for i, result in enumerate(results):
        status = "✓✓✓ SOLVED" if result['solved'] else "✗ FAILED"
        print(f"Puzzle {i+1}: {status} | Steps: {result['steps']} | Reward: {result['reward']:.0f} | Mistakes: {result['mistakes']}")
    
    print("\n" + "="*70)
    print("Hybrid Testing Complete!")
    print("="*70)
