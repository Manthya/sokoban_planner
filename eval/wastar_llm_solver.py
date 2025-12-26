#!/usr/bin/env python3
"""
Plateau-First LLM Sokoban Solver - THRESHOLD=0 EXPERIMENT
Tests if LLM guidance helps ALL puzzles (even easy ones) by starting immediately.
Key innovation: plateau_threshold=0 → LLM activates from expansion 1+
"""

import csv
import json
import time
import heapq
from pathlib import Path
from datetime import datetime
from typing import Set, Tuple

from sokoban.parser import parse_microban_file
from sokoban.state import SokobanState
from sokoban.simulator import corner_deadlock
from sokoban.push_actions import get_push_actions, apply_push_action_real
from policy.ollama_policy import OllamaPolicy


def box_goal_heuristic(state: SokobanState, cache: dict = None) -> float:
    """Sum of minimum distances from each box to nearest goal. Cached for performance."""
    if cache is not None:
        state_hash = hash(state)
        if state_hash in cache:
            return cache[state_hash]
    
    total = 0.0
    for box in state.boxes:
        min_dist = float('inf')
        for goal in state.targets:
            dist = abs(box[0] - goal[0]) + abs(box[1] - goal[1])
            min_dist = min(min_dist, dist)
        total += min_dist
    
    if cache is not None:
        cache[state_hash] = total
    return total


def plateau_first_astar_llm_compliant(
    start: SokobanState,
    policy,
    weight: float = 1.5,
    max_expansions: int = 100000,
    use_llm_ranking: bool = True,
    plateau_threshold: int = 100
):
    """
    Plateau-First A* with ONE-STEP LLM (constraint-compliant):
    1. Detects when search plateaus (f-score not improving)
    2. Gradually increases LLM control (0% → 90%)
    3. LLM returns ONE best action per call (not all actions)
    4. Only that action gets confidence boost, others neutral
    5. Priority blending: (1-α)*f_score + α*(-llm_confidence)
    """
    t0 = time.time()
    
    if start.is_goal():
        return {
            'solved': True,
            'actions': [],
            'expansions': 0,
            'time': 0.0,
            'llm_calls': 0
        }
    
    # Initialize
    counter = 0
    g_score = 0
    h_score = box_goal_heuristic(start)
    f_score = g_score + weight * h_score
    progress = len(start.boxes & start.targets) / len(start.boxes)
    
    # Priority: (blended_score, -progress, counter, g, state, action_history)
    open_set = [(f_score, -progress, counter, g_score, start, [])]
    visited: Set[int] = set()
    g_scores = {hash(start): g_score}
    heuristic_cache = {}
    expansions = 0
    llm_calls = 0
    
    # Plateau detection
    best_f_score = f_score
    last_f_improvement = 0
    llm_dominance = 0.0  # 0.0 = pure heuristic, 1.0 = pure LLM
    max_llm_calls = 500
    
    # Diagnostic logging
    last_log = 0
    
    while open_set and expansions < max_expansions:
        blended_score, _, _, g, current, action_history = heapq.heappop(open_set)
        
        state_hash = hash(current)
        if state_hash in visited:
            continue
        visited.add(state_hash)
        
        expansions += 1
        
        # Current f-score (without blending)
        current_h = box_goal_heuristic(current, heuristic_cache)
        current_f = g + weight * current_h
        
        # Track f-score improvement
        if current_f < best_f_score - 0.1:
            best_f_score = current_f
            last_f_improvement = expansions
        
        # Calculate plateau size
        plateau_size = expansions - last_f_improvement
        
        # CORE INNOVATION: Dynamic LLM dominance based on plateau severity
        if expansions > 100:
            llm_dominance = min(0.9, plateau_size / 200.0)
        
        # Diagnostic logging every 1000 expansions
        if expansions - last_log >= 1000:
            f_values = [t[0] for t in list(open_set)[:100]]
            if f_values:
                print(f"  Exp: {expansions}, Open: {len(open_set)}, "
                      f"F-range: {min(f_values):.1f}-{max(f_values):.1f}, "
                      f"LLM: {llm_calls}, Plateau: {plateau_size}, "
                      f"LLM-dom: {llm_dominance:.1%}")
            last_log = expansions
        
        # Get push-macro actions
        push_actions = get_push_actions(current)
        
        if not push_actions:
            continue
        
        # ONE-STEP LLM: Ask for ONE best action (constraint-compliant)
        llm_best_action = None
        should_call_llm = (
            use_llm_ranking and 
            len(push_actions) > 1 and 
            plateau_size > plateau_threshold and  # THRESHOLD=0: starts immediately
            llm_calls < max_llm_calls
        )
        
        if should_call_llm:
            try:
                best_action_result = policy.predict(current)
                llm_calls += 1
                
                if best_action_result and len(best_action_result) >= 2:
                    llm_best_action = (best_action_result[0], tuple(best_action_result[1]))
            except Exception as e:
                llm_best_action = None
        
        # Process each push action
        for direction, box_pos, walk_cost in push_actions:
            result = apply_push_action_real(current, direction, box_pos)
            
            if result is None:
                continue
            
            next_state, real_walk_cost = result
            next_hash = hash(next_state)
            new_g = g + real_walk_cost + 1  # real walk steps + 1 push
            
            # Transposition table
            if next_hash in g_scores and g_scores[next_hash] <= new_g:
                continue
            
            # Deadlock check
            if corner_deadlock(next_state):
                continue
            
            g_scores[next_hash] = new_g
            new_action_history = action_history + [(direction, box_pos, real_walk_cost)]
            
            # Check goal
            if next_state.is_goal():
                return {
                    'solved': True,
                    'actions': new_action_history,
                    'expansions': expansions,
                    'time': time.time() - t0,
                    'llm_calls': llm_calls
                }
            
            # Calculate f-score
            new_h = box_goal_heuristic(next_state, heuristic_cache)
            new_f = new_g + weight * new_h
            
            # Fuzzy matching for LLM action
            action_key = (direction, box_pos)
            is_llm_recommended = False
            
            if llm_best_action is not None:
                direction_match = (llm_best_action[0] == direction)
                box_nearby = (
                    abs(llm_best_action[1][0] - box_pos[0]) <= 1 and 
                    abs(llm_best_action[1][1] - box_pos[1]) <= 1
                )
                is_llm_recommended = direction_match and box_nearby
            
            action_confidence = 0.95 if is_llm_recommended else 0.5
            blended_priority = (1 - llm_dominance) * new_f + llm_dominance * (-action_confidence * 100)
            new_progress = len(next_state.boxes & next_state.targets) / len(next_state.boxes)
            
            counter += 1
            heapq.heappush(open_set, (
                blended_priority,
                -new_progress,
                counter,
                new_g,
                next_state,
                new_action_history
            ))
    
    return {
        'solved': False,
        'actions': [],
        'expansions': expansions,
        'time': time.time() - t0,
        'llm_calls': llm_calls
    }


def solve_level(state, microban_num, level_num, num_boxes, use_plateau=False):
    """Solve a single level with Plateau-First A*+LLM (threshold=0 or plateau mode)."""
    
    # Same expansions as optimized version
    if num_boxes <= 2:
        max_expansions = 60000
        weight = 3.0
    elif num_boxes <= 4:
        max_expansions = 150000
        weight = 3.0
    elif num_boxes <= 6:
        max_expansions = 450000
        weight = 3.0
    else:
        max_expansions = 450000
        weight = 3.0
    
    plateau_threshold = 100 if use_plateau else 0  # Plateau-adaptive vs THRESHOLD=0
    
    policy = OllamaPolicy(
        model_name="qwen2.5:3b",
        temperature=0.0,
        num_gpu=-1,
        num_thread=8,
        num_predict=30
    )
    
    result = plateau_first_astar_llm_compliant(
        start=state,
        policy=policy,
        weight=weight,
        max_expansions=max_expansions,
        use_llm_ranking=True,
        plateau_threshold=plateau_threshold
    )
    
    stats = policy.get_stats()
    
    return {
        'microban_num': microban_num,
        'level_num': level_num,
        'boxes': num_boxes,
        'solved': result['solved'],
        'moves': len(result['actions']) if result['solved'] else 0,
        'actions': result['actions'] if result['solved'] else [],
        'expansions': result['expansions'],
        'time': result['time'],
        'llm_calls': result['llm_calls'],
        'total_requests': stats['total_requests'],
        'cache_hits': stats['cache_hits'],
        'cache_hit_rate': stats['cache_hit_rate'],
        'weight': weight
    }


def save_progress_csv(results: list, output_file: Path):
    """Save results to CSV."""
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Microban#', 'Level#', 'Boxes', 'Solved', 
            'Moves', 'Expansions', 'LLM_Calls', 'Time(s)', 'Weight'
        ])
        writer.writerows(results)


def save_progress_json(results: list, output_file: Path):
    """Save results to JSON."""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)


def main():
    # Parse command-line arguments
    import argparse
    parser = argparse.ArgumentParser(
        description='WA* + LLM Sokoban Solver with Plateau Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python wastar_llm_solver.py                                    # THRESHOLD=0 mode, default Microban
  python wastar_llm_solver.py -plateau                           # Plateau-adaptive mode
  python wastar_llm_solver.py -microban data/custom_levels.txt   # THRESHOLD=0, custom file
  python wastar_llm_solver.py -plateau -microban data/hard.txt   # Plateau mode, custom file
        """
    )
    parser.add_argument(
        '-plateau',
        '--plateau',
        action='store_true',
        help='Use plateau-adaptive mode (LLM called only when search stalls)'
    )
    parser.add_argument(
        '-microban',
        '--microban',
        type=str,
        default='data/microban_sample.txt',
        help='Path to Microban file (default: data/microban_sample.txt)'
    )
    
    args = parser.parse_args()
    use_plateau = args.plateau
    microban_path = args.microban
    
    print("=" * 80)
    if use_plateau:
        print("WA* + LLM PLATEAU-ADAPTIVE MODE")
        print("LLM called strategically when search stalls (plateau detection)")
        print("plateau_threshold = 100 → LLM activates after 100 expansions without improvement")
    else:
        print("WA* + LLM THRESHOLD=0 EXPERIMENT")
        print("Testing if LLM guidance helps ALL puzzles (even easy ones)")
        print("plateau_threshold = 0 → LLM starts at expansion 1+")
        print("Compares with adaptive (50/100/150) that saves LLM for hard cases")
    print(f"Microban file: {microban_path}")
    print("=" * 80)
    
    all_levels = parse_microban_file(microban_path)
    
    microban_numbers = []
    with open(microban_path, 'r') as f:
        for line in f:
            if line.strip().startswith(';'):
                parts = line.strip()[1:].strip().split()
                if parts and parts[0].isdigit():
                    microban_numbers.append(int(parts[0]))
    
    output_dir = Path("data/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_suffix = "plateau" if use_plateau else "threshold0"
    csv_file = output_dir / f"wastar_{mode_suffix}_{timestamp}.csv"
    json_file = output_dir / f"wastar_{mode_suffix}_{timestamp}.json"
    
    print(f"\nTesting {len(all_levels)} unsolved levels...")
    print(f"CSV: {csv_file}")
    print(f"JSON: {json_file}\n")
    
    csv_results = []
    json_results = []
    
    for level_idx, state in enumerate(all_levels):
        level_num = level_idx + 1
        microban_num = microban_numbers[level_idx] if level_idx < len(microban_numbers) else level_num
        num_boxes = len(state.boxes)
        
        print(f"[{level_num}/{len(all_levels)}] Microban #{microban_num} ({num_boxes} boxes)...")
        
        try:
            result = solve_level(state, microban_num, level_num, num_boxes, use_plateau)
            
            if result['solved']:
                print(f"  ✓ SOLVED in {result['time']:.1f}s ({result['moves']} pushes, {result['llm_calls']} LLM calls)")
            else:
                print(f"  ✗ FAILED ({result['expansions']} expansions, {result['llm_calls']} LLM calls, {result['time']:.1f}s)")
            
            csv_results.append([
                result['microban_num'],
                result['level_num'],
                result['boxes'],
                'Yes' if result['solved'] else 'No',
                result['moves'],
                result['expansions'],
                result['llm_calls'],
                f"{result['time']:.3f}",
                f"{result['weight']:.1f}"
            ])
            
            json_results.append(result)
            
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            csv_results.append([microban_num, level_num, num_boxes, 'Error', 0, 0, 0, 0, '0.0'])
            json_results.append({
                'microban_num': microban_num,
                'level_num': level_num,
                'boxes': num_boxes,
                'solved': False,
                'error': str(e)
            })
        
        save_progress_csv(csv_results, csv_file)
        save_progress_json(json_results, json_file)
    
    print("\n" + "=" * 80)
    if use_plateau:
        print("PLATEAU-ADAPTIVE MODE RESULTS")
    else:
        print("THRESHOLD=0 EXPERIMENT RESULTS")
    print("=" * 80)
    
    total = len(json_results)
    solved = sum(1 for r in json_results if r.get('solved', False))
    
    print(f"\nTotal: {total}")
    print(f"Solved: {solved} ({100*solved/total:.1f}%)")
    
    if use_plateau:
        print(f"\nPlateau-adaptive mode: LLM called strategically when search stalls")
        print(f"More efficient: Saves LLM calls on easier puzzles")
    else:
        print(f"\nExpected: Same or +1-2 solves vs adaptive")
        print(f"But: Much slower due to LLM overhead on all puzzles")
    
    if solved > 0:
        solved_results = [r for r in json_results if r.get('solved', False)]
        print(f"\nAvg Time: {sum(r['time'] for r in solved_results)/solved:.2f}s")
        print(f"Avg LLM Calls: {sum(r['llm_calls'] for r in solved_results)/solved:.1f}")
    
    print(f"\n✓ Results saved to {csv_file}")


if __name__ == "__main__":
    main()
