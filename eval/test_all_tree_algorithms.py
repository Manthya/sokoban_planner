#!/usr/bin/env python3
"""Compare different tree search algorithms on Sokoban puzzles."""

import csv
from pathlib import Path
from datetime import datetime

from sokoban import parse_microban_file, build_state_from_lines
from search import (
    beam_search, astar_search, astar_search_weighted,
    bfs_search, iterative_deepening_search, mcts_search
)
from policy import GreedyPolicy


def test_simple_puzzle_all_algorithms():
    """Test all algorithms on a simple puzzle."""
    print("=" * 70)
    print("Testing All Algorithms on Simple Puzzle")
    print("=" * 70)
    
    lines = [
        "#####",
        "#@$.#",
        "#####",
    ]
    
    state = build_state_from_lines(lines)
    print("\nInitial state:")
    print(state.render_ascii())
    print()
    
    results = {}
    
    # 1. BFS
    print("Running BFS...")
    result = bfs_search(state, max_expansions=10000)
    results['BFS'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Time: {result.time_sec:.3f}s")
    
    # 2. Iterative Deepening
    print("Running Iterative Deepening...")
    result = iterative_deepening_search(state, max_depth=50)
    results['ID-DFS'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Time: {result.time_sec:.3f}s")
    
    # 3. A*
    print("Running A*...")
    result = astar_search(state, max_expansions=10000)
    results['A*'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Time: {result.time_sec:.3f}s")
    
    # 4. Weighted A*
    print("Running Weighted A* (w=1.5)...")
    result = astar_search_weighted(state, weight=1.5, max_expansions=10000)
    results['WA*-1.5'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Time: {result.time_sec:.3f}s")
    
    # 5. MCTS
    print("Running MCTS...")
    result = mcts_search(state, max_simulations=1000, max_depth=50)
    results['MCTS'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Sims: {result.simulations}, "
          f"Time: {result.time_sec:.3f}s")
    
    # 6. Beam Search
    print("Running Beam Search (w=32)...")
    policy = GreedyPolicy()
    result = beam_search(state, policy, beam_width=32, max_depth=50)
    results['Beam-32'] = result
    print(f"  Solved: {result.solved}, Moves: {len(result.solution)}, "
          f"Expansions: {result.expansions}, Time: {result.time_sec:.3f}s")
    
    return results


def compare_on_microban(microban_path: str, level_nums: list[int]):
    """Compare algorithms on Microban levels."""
    print("\n" + "=" * 70)
    print("Comparing Algorithms on Microban Levels")
    print("=" * 70)
    
    all_levels = parse_microban_file(microban_path)
    policy = GreedyPolicy()
    
    # Extract actual Microban numbers from file
    microban_numbers = []
    with open(microban_path, 'r') as f:
        for line in f:
            if line.strip().startswith(';'):
                # Extract number from comment like "; 1" or "; 44 'Duh!'"
                parts = line.strip()[1:].strip().split()
                if parts and parts[0].isdigit():
                    microban_numbers.append(int(parts[0]))
    
    algorithms = {
        'BFS': lambda s: bfs_search(s, max_expansions=50000),
        'A*': lambda s: astar_search(s, max_expansions=50000),
        'WA*-1.5': lambda s: astar_search_weighted(s, weight=1.5, max_expansions=50000),
        'WA*-2.0': lambda s: astar_search_weighted(s, weight=2.0, max_expansions=50000),
        'MCTS': lambda s: mcts_search(s, max_simulations=5000, max_depth=100),
        'Beam-32': lambda s: beam_search(s, policy, beam_width=32, max_depth=200),
        'Beam-64': lambda s: beam_search(s, policy, beam_width=64, max_depth=200),
    }
    
    results = {alg: [] for alg in algorithms}
    
    for idx, level_num in enumerate(level_nums):
        if level_num > len(all_levels):
            print(f"\nLevel {level_num} not found (only {len(all_levels)} levels)")
            continue
        
        state = all_levels[level_num - 1]
        microban_num = microban_numbers[idx] if idx < len(microban_numbers) else level_num
        print(f"\n--- Microban #{microban_num} (Level {level_num}) ---")
        
        for alg_name, alg_func in algorithms.items():
            try:
                result = alg_func(state)
                results[alg_name].append(result)
                
                status = "✓" if result.solved else "✗"
                moves = len(result.solution) if result.solved else 0
                print(f"  {alg_name:12s} {status} | moves={moves:3d} | "
                      f"exp={result.expansions:6d} | time={result.time_sec:.3f}s")
            except Exception as e:
                print(f"  {alg_name:12s} ERROR: {e}")
                results[alg_name].append(None)
    
    return results, level_nums, microban_numbers


def save_results_to_csv(results: dict, level_nums: list[int], microban_numbers: list[int], output_dir: str = "data/results"):
    """Save detailed results and summary to CSV files."""
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results
    detailed_file = output_path / f"detailed_results_{timestamp}.csv"
    with open(detailed_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Microban#', 'Level#', 'Algorithm', 'Solved', 'Moves', 'Expansions', 'Time(s)'])
        
        for idx, level_num in enumerate(level_nums):
            microban_num = microban_numbers[idx] if idx < len(microban_numbers) else level_num
            for alg_name, alg_results in results.items():
                if idx < len(alg_results) and alg_results[idx] is not None:
                    result = alg_results[idx]
                    writer.writerow([
                        microban_num,
                        level_num,
                        alg_name,
                        'Yes' if result.solved else 'No',
                        len(result.solution) if result.solved else 0,
                        result.expansions,
                        f"{result.time_sec:.3f}"
                    ])
    
    print(f"\n✓ Detailed results saved to: {detailed_file}")
    
    # Save summary statistics
    summary_file = output_path / f"summary_{timestamp}.csv"
    with open(summary_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Algorithm', 'Solved', 'Total', 'Success%', 'Avg_Moves', 'Avg_Expansions', 'Avg_Time(s)'])
        
        for alg_name, alg_results in results.items():
            valid_results = [r for r in alg_results if r is not None]
            if not valid_results:
                continue
            
            solved = sum(1 for r in valid_results if r.solved)
            total = len(valid_results)
            success_rate = 100 * solved / total if total > 0 else 0
            
            if solved > 0:
                avg_moves = sum(len(r.solution) for r in valid_results if r.solved) / solved
                avg_exp = sum(r.expansions for r in valid_results if r.solved) / solved
                avg_time = sum(r.time_sec for r in valid_results if r.solved) / solved
            else:
                avg_moves = avg_exp = avg_time = 0
            
            writer.writerow([
                alg_name,
                solved,
                total,
                f"{success_rate:.1f}",
                f"{avg_moves:.1f}" if solved > 0 else "N/A",
                f"{avg_exp:.0f}" if solved > 0 else "N/A",
                f"{avg_time:.3f}" if solved > 0 else "N/A"
            ])
    
    print(f"✓ Summary saved to: {summary_file}")


def print_summary(results: dict):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("Summary Statistics")
    print("=" * 70)
    
    for alg_name, alg_results in results.items():
        # Filter out None results
        valid_results = [r for r in alg_results if r is not None]
        if not valid_results:
            continue
        
        solved = sum(1 for r in valid_results if r.solved)
        total = len(valid_results)
        
        if solved > 0:
            avg_moves = sum(len(r.solution) for r in valid_results if r.solved) / solved
            avg_time = sum(r.time_sec for r in valid_results if r.solved) / solved
            avg_exp = sum(r.expansions for r in valid_results if r.solved) / solved
        else:
            avg_moves = avg_time = avg_exp = 0
        
        print(f"\n{alg_name}:")
        print(f"  Solved: {solved}/{total} ({100*solved/total:.1f}%)")
        if solved > 0:
            print(f"  Avg moves: {avg_moves:.1f}")
            print(f"  Avg expansions: {avg_exp:.0f}")
            print(f"  Avg time: {avg_time:.3f}s")


def main():
    # Test 1: Simple puzzle with all algorithms
    print("\n")
    simple_results = test_simple_puzzle_all_algorithms()
    
    # Verify solution
    print("\n" + "=" * 70)
    print("Solution Verification")
    print("=" * 70)
    for alg, result in simple_results.items():
        if result.solved:
            print(f"{alg:12s}: {' '.join(result.solution)}")
    
    # Test 2: Compare on Microban levels
    microban_path = "data/Microban.txt"
    # Test all levels in the file
    from sokoban import parse_microban_file
    all_levels = parse_microban_file(microban_path)
    test_levels = list(range(1, len(all_levels) + 1))
    print(f"\nTesting {len(test_levels)} Microban levels...")
    
    microban_results, level_nums, microban_numbers = compare_on_microban(microban_path, test_levels)
    
    # Test 3: Print summary
    print_summary(microban_results)
    
    # Test 4: Save results to CSV
    save_results_to_csv(microban_results, level_nums, microban_numbers)
    
    print("\n" + "=" * 70)
    print("Algorithm comparison complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
