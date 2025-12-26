#!/usr/bin/env python3
"""
Compare different tree search algorithms on Sokoban puzzles (Push-Macro Edition).
NO LLM - Pure symbolic search with push-only actions for fair baseline comparison.
"""

import csv
import time
import heapq
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass

from sokoban.parser import parse_microban_file
from sokoban.state import SokobanState
from sokoban.simulator import corner_deadlock
from sokoban.push_actions import get_push_actions, apply_push_action_real  # Push-macro imports

# --- Push-Macro A* (Baseline from your optimized code, no LLM) ---
@dataclass
class PushMacroResult:
    solved: bool
    solution: List[Tuple]  # List of (direction, box_pos, walk_cost)
    expansions: int
    time_sec: float

def box_goal_heuristic(state: SokobanState) -> float:
    """Sum of minimum distances from each box to nearest goal. Admissible."""
    total = 0.0
    for box in state.boxes:
        min_dist = float('inf')
        for goal in state.targets:
            dist = abs(box[0] - goal[0]) + abs(box[1] - goal[1])
            min_dist = min(min_dist, dist)
        total += min_dist
    return total

def push_macro_astar(
    start: SokobanState,
    weight: float = 1.5,
    max_expansions: int = 100000,
    prune_deadlocks: bool = True
) -> PushMacroResult:
    """Weighted A* over PUSH-MACRO actions only (no walking)."""
    t0 = time.time()
    
    if start.is_goal():
        return PushMacroResult(True, [], 0, 0.0)
    
    counter = 0
    g_score = 0
    h_score = box_goal_heuristic(start)
    f_score = g_score + weight * h_score
    progress = len(start.boxes & start.targets) / len(start.boxes)
    
    # Store (f, llm_rank=0, -progress, counter, g, state, path)
    open_set = [(f_score, 0, -progress, counter, g_score, start, [])]
    visited: Set[int] = set()
    expansions = 0
    
    while open_set and expansions < max_expansions:
        _, _, _, _, g, current, path = heapq.heappop(open_set)
        state_hash = hash(current)
        
        if state_hash in visited:
            continue
        visited.add(state_hash)
        expansions += 1
        
        # Get PUSH actions only
        push_actions = get_push_actions(current)
        if not push_actions:
            continue
        
        for direction, box_pos, walk_cost in push_actions:
            result = apply_push_action_real(current, direction, box_pos)
            if result is None:
                continue
            
            next_state, real_walk_cost = result
            
            if prune_deadlocks and corner_deadlock(next_state):
                continue
            
            next_hash = hash(next_state)
            if next_hash in visited:
                continue
            
            new_g = g + real_walk_cost + 1  # real walk + push cost
            new_path = path + [(direction, box_pos, real_walk_cost)]
            
            if next_state.is_goal():
                return PushMacroResult(True, new_path, expansions, time.time() - t0)
            
            new_h = box_goal_heuristic(next_state)
            new_f = new_g + weight * new_h
            new_progress = len(next_state.boxes & next_state.targets) / len(next_state.boxes)
            counter += 1
            
            heapq.heappush(open_set, (new_f, 0, -new_progress, counter, new_g, next_state, new_path))
    
    return PushMacroResult(False, [], expansions, time.time() - t0)

# --- BFS (Push-Macro) ---
def push_macro_bfs(start: SokobanState, max_expansions: int = 50000) -> PushMacroResult:
    """BFS over push actions only."""
    t0 = time.time()
    if start.is_goal():
        return PushMacroResult(True, [], 0, 0.0)
    
    from collections import deque
    queue = deque([(start, [])])
    visited = set()
    expansions = 0
    
    while queue and expansions < max_expansions:
        current, path = queue.popleft()
        state_hash = hash(current)
        if state_hash in visited:
            continue
        visited.add(state_hash)
        expansions += 1
        
        push_actions = get_push_actions(current)
        for direction, box_pos, walk_cost in push_actions:
            result = apply_push_action_real(current, direction, box_pos)
            if result is None:
                continue
            next_state, real_walk_cost = result
            if corner_deadlock(next_state):
                continue
            
            next_hash = hash(next_state)
            if next_hash in visited:
                continue
            
            new_path = path + [(direction, box_pos, real_walk_cost)]
            if next_state.is_goal():
                return PushMacroResult(True, new_path, expansions, time.time() - t0)
            queue.append((next_state, new_path))
    
    return PushMacroResult(False, [], expansions, time.time() - t0)

# --- Iterative Deepening DFS (Push-Macro) ---
def push_macro_iddfs(start: SokobanState, max_depth: int = 50, max_expansions: int = 50000) -> PushMacroResult:
    """Iterative Deepening DFS over push actions."""
    t0 = time.time()
    depth = 0
    
    while depth <= max_depth:
        stack = [(start, [], depth)]
        visited = set()
        expansions = 0
        
        while stack and expansions < max_expansions:
            current, path, remaining_depth = stack.pop()
            state_hash = hash(current)
            if state_hash in visited:
                continue
            visited.add(state_hash)
            expansions += 1
            
            if current.is_goal():
                return PushMacroResult(True, path, expansions, time.time() - t0)
            
            if remaining_depth <= 0:
                continue
            
            push_actions = get_push_actions(current)
            for direction, box_pos, walk_cost in reversed(push_actions):  # DFS order
                result = apply_push_action_real(current, direction, box_pos)
                if result is None:
                    continue
                next_state, real_walk_cost = result
                if corner_deadlock(next_state):
                    continue
                stack.append((next_state, path + [(direction, box_pos, real_walk_cost)], remaining_depth - 1))
        
        depth += 1
    
    return PushMacroResult(False, [], expansions, time.time() - t0)

# --- Beam Search (Push-Macro, Heuristic-based) ---
def push_macro_beam_search(
    start: SokobanState, 
    beam_width: int = 32, 
    max_depth: int = 200,
    max_expansions: int = 50000
) -> PushMacroResult:
    """Beam search over push actions (using heuristic, no LLM)."""
    
    t0 = time.time()
    beams = [(start, [])]  # (state, path)
    expansions = 0
    
    for depth in range(max_depth):
        if not beams or expansions >= max_expansions:
            break
        
        next_beams = []
        for current, path in beams:
            expansions += 1
            
            push_actions = get_push_actions(current)
            candidates = []
            
            for direction, box_pos, walk_cost in push_actions:
                result = apply_push_action_real(current, direction, box_pos)
                if result is None:
                    continue
                next_state, real_walk_cost = result
                if corner_deadlock(next_state):
                    continue
                
                if next_state.is_goal():
                    return PushMacroResult(True, path + [(direction, box_pos, real_walk_cost)], expansions, time.time() - t0)
                
                # Use heuristic score for ranking (lower h-value is better)
                h_score = box_goal_heuristic(next_state)
                candidates.append((h_score, next_state, path + [(direction, box_pos, real_walk_cost)]))
            
            # Add all candidates to next_beams
            next_beams.extend(candidates)
        
        # Sort all candidates by heuristic and keep top beam_width
        next_beams.sort(key=lambda x: (x[0], len(x[2])))  # Sort by h-score, then path length
        # Extract only (state, path) tuples, discarding the score
        beams = [(state, path) for _, state, path in next_beams[:beam_width]]
    
    return PushMacroResult(False, [], expansions, time.time() - t0)

# --- Test Harness (Same format as your LLM solver) ---
def test_all_algorithms_push_macro(state: SokobanState, microban_num: int, level_num: int, num_boxes: int):
    """Test all algorithms on one level with push-macros."""
    print(f"[{level_num}] Microban #{microban_num} ({num_boxes} boxes) - Push-Macro Baseline")
    
    # Adaptive limits based on box count
    if num_boxes <= 2:
        max_exp = 30000
    elif num_boxes <= 4:
        max_exp = 50000
    else:
        max_exp = 100000
    
    results = {}
    
    # 1. Push-Macro BFS
    print("  Running Push-BFS...")
    result = push_macro_bfs(state, max_expansions=max_exp)
    results["Push-BFS"] = result
    status = "✓" if result.solved else "✗"
    print(f"  Push-BFS: {status} ({len(result.solution)} pushes, {result.expansions:,} exp, {result.time_sec:.1f}s)")
    
    # 2. Push-Macro A*
    print("  Running Push-A*...")
    result = push_macro_astar(state, weight=1.0, max_expansions=max_exp)
    results["Push-A*"] = result
    status = "✓" if result.solved else "✗"
    print(f"  Push-A*: {status} ({len(result.solution)} pushes, {result.expansions:,} exp, {result.time_sec:.1f}s)")
    
    # 3. Push-Macro WA* (w=1.5)
    print("  Running Push-WA* (w=1.5)...")
    result = push_macro_astar(state, weight=1.5, max_expansions=max_exp)
    results["Push-WA1.5"] = result
    status = "✓" if result.solved else "✗"
    print(f"  Push-WA1.5: {status} ({len(result.solution)} pushes, {result.expansions:,} exp, {result.time_sec:.1f}s)")
    
    # 4. Push-Macro IDDFS
    print("  Running Push-IDDFS...")
    result = push_macro_iddfs(state, max_depth=50, max_expansions=max_exp)
    results["Push-IDDFS"] = result
    status = "✓" if result.solved else "✗"
    print(f"  Push-IDDFS: {status} ({len(result.solution)} pushes, {result.expansions:,} exp, {result.time_sec:.1f}s)")
    
    # 5. Push-Macro Beam (w=32)
    print("  Running Push-Beam (w=32)...")
    result = push_macro_beam_search(state, beam_width=32, max_depth=100, max_expansions=max_exp)
    results["Push-Beam32"] = result
    status = "✓" if result.solved else "✗"
    print(f"  Push-Beam32: {status} ({len(result.solution)} pushes, {result.expansions:,} exp, {result.time_sec:.1f}s)")
    
    return results

def main():
    print("=" * 80)
    print("ALL TREE ALGORITHMS - PUSH-MACRO BASELINE (NO LLM)")
    print("Fair comparison against your LLM solver")
    print("=" * 80)
    
    microban_path = "data/microban_full.txt"
    all_levels = parse_microban_file(microban_path)
    
    # Extract Microban numbers
    microban_numbers = []
    with open(microban_path, 'r') as f:
        for line in f:
            if line.strip().startswith(";"):
                parts = line.strip()[1:].strip().split()
                if parts and parts[0].isdigit():
                    microban_numbers.append(int(parts[0]))
    
    print(f"\nTesting {len(all_levels)} hard levels (previously failed for A*/WA*)...")
    
    all_results = {}
    
    for idx, state in enumerate(all_levels):
        level_num = idx + 1
        microban_num = microban_numbers[idx] if idx < len(microban_numbers) else level_num
        num_boxes = len(state.boxes)
        
        print(f"\n--- [{level_num}/{len(all_levels)}] Microban #{microban_num} ({num_boxes} boxes) ---")
        
        try:
            results = test_all_algorithms_push_macro(state, microban_num, level_num, num_boxes)
            all_results[microban_num] = results
        except Exception as e:
            print(f"ERROR: {e}")
    
    # Summary
    print("\n" + "="*80)
    print("FINAL SUMMARY - PUSH-MACRO BASELINES")
    print("="*80)
    
    solved_count = {}
    total_levels = len(all_results)
    
    if total_levels == 0:
        print("No levels were tested!")
    else:
        for alg_name in ["Push-BFS", "Push-A*", "Push-WA1.5", "Push-IDDFS", "Push-Beam32"]:
            solved = sum(1 for results in all_results.values() if results and alg_name in results and results[alg_name].solved)
            solved_count[alg_name] = solved
            print(f"{alg_name:12}: {solved}/{total_levels} solved ({100*solved/total_levels:.1f}%)")
    
    print("\n✓ Push-macro baselines complete!")
    if total_levels > 0:
        print("Compare these numbers against your LLM solver results.")

if __name__ == "__main__":
    main()
