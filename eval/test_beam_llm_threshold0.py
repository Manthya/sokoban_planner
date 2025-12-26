#!/usr/bin/env python3
"""
Beam Search + LLM with Adaptive Modes
Supports two modes:
  1. THRESHOLD=0 (default): LLM called every depth
  2. PLATEAU (with -plateau flag): LLM called based on plateau detection
"""

import csv
import json
import time
import sys
import argparse
import heapq
from pathlib import Path
from datetime import datetime
from typing import Set, Tuple, List
from dataclasses import dataclass

from sokoban.parser import parse_microban_file
from sokoban.state import SokobanState
from sokoban.simulator import corner_deadlock
from sokoban.push_actions import get_push_actions, apply_push_action_real
from policy.ollama_policy import OllamaPolicy


def box_goal_heuristic(state: SokobanState, cache: dict = None) -> float:
    """Sum of minimum distances from each box to nearest goal."""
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


@dataclass
class BeamState:
    """State in beam with metadata."""
    state: SokobanState
    g_cost: int
    h_cost: float
    actions: List[Tuple]
    llm_boost: float = 0.0
    
    def f_cost(self, weight: float = 2.0, llm_weight: float = 0.6) -> float:
        """Priority score for beam ranking."""
        return self.g_cost + weight * self.h_cost - llm_weight * self.llm_boost * 100


def beam_search_llm(
    start: SokobanState,
    policy,
    beam_width: int = 32,
    max_depth: int = 100,
    weight: float = 2.0,
    llm_weight: float = 0.6,
    max_llm_calls: int = 500,
    use_plateau: bool = False,
    plateau_threshold: int = 10
):
    """
    Beam Search with LLM guidance.
    
    Args:
        use_plateau: If True, use plateau-based LLM calls; if False, call every depth
        plateau_threshold: Min depth before LLM consultation (only when use_plateau=True)
    """
    t0 = time.time()
    
    if start.is_goal():
        return {
            'solved': True,
            'actions': [],
            'depth': 0,
            'expansions': 0,
            'time': 0.0,
            'llm_calls': 0
        }
    
    h_start = box_goal_heuristic(start)
    initial_state = BeamState(
        state=start,
        g_cost=0,
        h_cost=h_start,
        actions=[]
    )
    
    beam = [initial_state]
    visited: Set[int] = {hash(start)}
    heuristic_cache = {}
    expansions = 0
    llm_calls = 0
    
    # For plateau detection (only used when use_plateau=True)
    best_f_score = h_start
    last_improvement = 0
    
    for depth in range(max_depth):
        if not beam:
            break
        
        print(f"  Depth: {depth}, Beam size: {len(beam)}, "
              f"Expansions: {expansions}, LLM calls: {llm_calls}")
        
        candidates = []
        
        for beam_state in beam:
            push_actions = get_push_actions(beam_state.state)
            
            if not push_actions:
                continue
            
            # Decide whether to call LLM based on mode
            llm_recommended_action = None
            should_call_llm = False
            
            if len(push_actions) > 1 and llm_calls < max_llm_calls:
                if use_plateau:
                    # PLATEAU MODE: Call LLM when search plateaus
                    current_f = beam_state.g_cost + weight * beam_state.h_cost
                    if current_f < best_f_score - 0.1:
                        best_f_score = current_f
                        last_improvement = depth
                    
                    plateau_size = depth - last_improvement
                    should_call_llm = plateau_size > plateau_threshold
                else:
                    # THRESHOLD=0 MODE: Call LLM every depth
                    should_call_llm = True
            
            if should_call_llm:
                try:
                    best_action_result = policy.predict(beam_state.state)
                    llm_calls += 1
                    
                    if best_action_result and len(best_action_result) >= 2:
                        llm_direction = best_action_result[0]
                        llm_box_pos = tuple(best_action_result[1])
                        llm_recommended_action = (llm_direction, llm_box_pos)
                except:
                    pass
            
            for direction, box_pos, walk_cost in push_actions:
                result = apply_push_action_real(beam_state.state, direction, box_pos)
                
                if result is None:
                    continue
                
                next_state, real_walk_cost = result
                next_hash = hash(next_state)
                
                if next_hash in visited:
                    continue
                
                if corner_deadlock(next_state):
                    continue
                
                visited.add(next_hash)
                expansions += 1
                
                new_g = beam_state.g_cost + real_walk_cost + 1
                new_h = box_goal_heuristic(next_state, heuristic_cache)
                new_actions = beam_state.actions + [(direction, box_pos, real_walk_cost)]
                
                is_llm_recommended = False
                
                if llm_recommended_action:
                    direction_match = (llm_recommended_action[0] == direction)
                    box_nearby = (
                        abs(llm_recommended_action[1][0] - box_pos[0]) <= 1 and
                        abs(llm_recommended_action[1][1] - box_pos[1]) <= 1
                    )
                    is_llm_recommended = direction_match and box_nearby
                
                llm_boost = 0.95 if is_llm_recommended else 0.0
                
                if next_state.is_goal():
                    return {
                        'solved': True,
                        'actions': new_actions,
                        'depth': depth + 1,
                        'expansions': expansions,
                        'time': time.time() - t0,
                        'llm_calls': llm_calls
                    }
                
                candidate = BeamState(
                    state=next_state,
                    g_cost=new_g,
                    h_cost=new_h,
                    actions=new_actions,
                    llm_boost=llm_boost
                )
                candidates.append(candidate)
        
        if not candidates:
            break
        
        candidates.sort(key=lambda s: s.f_cost(weight, llm_weight))
        
        adaptive_width = min(beam_width * 2, beam_width + depth // 10)
        beam = candidates[:adaptive_width]
    
    return {
        'solved': False,
        'actions': [],
        'depth': depth,
        'expansions': expansions,
        'time': time.time() - t0,
        'llm_calls': llm_calls
    }


def solve_level(state, microban_num, level_num, num_boxes, use_plateau=False):
    """Solve with Beam+LLM (supports both modes)."""
    
    if num_boxes <= 2:
        beam_width = 24
        max_depth = 90
        weight = 2.0
    elif num_boxes <= 4:
        beam_width = 48
        max_depth = 120
        weight = 2.0
    elif num_boxes <= 6:
        beam_width = 72
        max_depth = 150
        weight = 2.5
    else:
        beam_width = 96
        max_depth = 180
        weight = 3.0
    
    policy = OllamaPolicy(
        model_name="qwen2.5:3b",
        temperature=0.0,
        num_gpu=-1,
        num_thread=8,
        num_predict=30
    )
    
    result = beam_search_llm(
        start=state,
        policy=policy,
        beam_width=beam_width,
        max_depth=max_depth,
        weight=weight,
        llm_weight=0.6,
        max_llm_calls=500,
        use_plateau=use_plateau,
        plateau_threshold=10 if use_plateau else 0
    )
    
    stats = policy.get_stats()
    
    return {
        'microban_num': microban_num,
        'level_num': level_num,
        'boxes': num_boxes,
        'solved': result['solved'],
        'moves': len(result['actions']) if result['solved'] else 0,
        'actions': result['actions'] if result['solved'] else [],
        'depth': result['depth'],
        'expansions': result['expansions'],
        'time': result['time'],
        'llm_calls': result['llm_calls'],
        'total_requests': stats['total_requests'],
        'cache_hits': stats['cache_hits'],
        'cache_hit_rate': stats['cache_hit_rate']
    }


def save_progress_csv(results: list, output_file: Path):
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Microban#', 'Level#', 'Boxes', 'Solved', 
            'Moves', 'Depth', 'Expansions', 'LLM_Calls', 'Time(s)'
        ])
        writer.writerows(results)


def save_progress_json(results: list, output_file: Path):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Beam Search + LLM Sokoban Solver with Adaptive Modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_beam_llm_threshold0.py                                    # THRESHOLD=0 mode, default Microban
  python test_beam_llm_threshold0.py -plateau                           # PLATEAU mode, default Microban
  python test_beam_llm_threshold0.py -microban data/custom_levels.txt   # THRESHOLD=0, custom file
  python test_beam_llm_threshold0.py -plateau -microban data/hard.txt   # PLATEAU mode, custom file
        """
    )
    parser.add_argument(
        '-plateau',
        '--plateau',
        action='store_true',
        help='Use plateau-based LLM calling instead of threshold=0'
    )
    parser.add_argument(
        '-microban',
        '--microban',
        type=str,
        default='data/microban_full.txt',
        help='Path to Microban file (default: data/microban_full.txt)'
    )
    
    args = parser.parse_args()
    use_plateau = args.plateau
    microban_path = args.microban
    
    # Print mode information
    print("=" * 80)
    if use_plateau:
        print("BEAM SEARCH + LLM - PLATEAU MODE")
        print("LLM guidance based on plateau detection")
        print("Adaptive: LLM calls increase when search progress stalls")
    else:
        print("BEAM SEARCH + LLM - THRESHOLD=0 MODE")
        print("LLM guidance at EVERY depth")
        print("Immediate: Calls LLM every single depth level")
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
    csv_file = output_dir / f"beam_{mode_suffix}_{timestamp}.csv"
    json_file = output_dir / f"beam_{mode_suffix}_{timestamp}.json"
    
    print(f"\nTesting {len(all_levels)} unsolved levels...")
    print(f"Mode: {'PLATEAU' if use_plateau else 'THRESHOLD=0'}")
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
            result = solve_level(state, microban_num, level_num, num_boxes, use_plateau=use_plateau)
            
            if result['solved']:
                print(f"  ✓ SOLVED in {result['time']:.1f}s ({result['moves']} pushes, "
                      f"depth {result['depth']}, {result['llm_calls']} LLM calls)")
            else:
                print(f"  ✗ FAILED (depth {result['depth']}, "
                      f"{result['expansions']} expansions, {result['llm_calls']} LLM, {result['time']:.1f}s)")
            
            csv_results.append([
                result['microban_num'],
                result['level_num'],
                result['boxes'],
                'Yes' if result['solved'] else 'No',
                result['moves'],
                result['depth'],
                result['expansions'],
                result['llm_calls'],
                f"{result['time']:.3f}"
            ])
            
            json_results.append(result)
            
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            csv_results.append([microban_num, level_num, num_boxes, 'Error', 0, 0, 0, 0, 0])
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
    print(f"{('PLATEAU' if use_plateau else 'THRESHOLD=0').upper()} EXPERIMENT RESULTS")
    print("=" * 80)
    
    total = len(json_results)
    solved = sum(1 for r in json_results if r.get('solved', False))
    
    print(f"\nTotal: {total}")
    print(f"Solved: {solved} ({100*solved/total:.1f}%)")
    
    if use_plateau:
        print(f"Expected: Similar to adaptive Beam (4-8 solves)")
        print(f"Benefit: Fewer LLM calls than THRESHOLD=0")
    else:
        print(f"Expected: Similar solve rate as adaptive Beam")
        print(f"Cost: More LLM calls due to every-depth consultation")
    
    if solved > 0:
        solved_results = [r for r in json_results if r.get('solved', False)]
        print(f"\nAvg Time: {sum(r['time'] for r in solved_results)/solved:.2f}s")
        print(f"Avg Depth: {sum(r['depth'] for r in solved_results)/solved:.1f}")
        print(f"Avg LLM Calls: {sum(r['llm_calls'] for r in solved_results)/solved:.1f}")
    
    print(f"\n✓ Results saved to {csv_file}")


if __name__ == "__main__":
    main()
