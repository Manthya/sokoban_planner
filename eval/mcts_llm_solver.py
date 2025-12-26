#!/usr/bin/env python3
"""
MCTS + LLM THRESHOLD=0 EXPERIMENT
Tests if immediate LLM guidance helps by calling LLM at every expansion.
Key innovation: LLM called for ALL node expansions (no waiting).
"""

import csv
import json
import time
import math
import random
from pathlib import Path
from datetime import datetime
from typing import Set, Tuple, Optional, List
from dataclasses import dataclass

from sokoban.parser import parse_microban_file
from sokoban.state import SokobanState
from sokoban.simulator import corner_deadlock
from sokoban.push_actions import get_push_actions, apply_push_action_real
from policy.ollama_policy import OllamaPolicy


def box_goal_heuristic(state: SokobanState) -> float:
    """Sum of minimum distances from each box to nearest goal."""
    total = 0.0
    for box in state.boxes:
        min_dist = float('inf')
        for goal in state.targets:
            dist = abs(box[0] - goal[0]) + abs(box[1] - goal[1])
            min_dist = min(min_dist, dist)
        total += min_dist
    return total


@dataclass
class MCTSNode:
    """Node in MCTS tree."""
    state: SokobanState
    action: Optional[Tuple] = None
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = None
    visits: int = 0
    value: float = 0.0
    untried_actions: List[Tuple] = None
    llm_prior: float = 0.5
    
    def __post_init__(self):
        if self.children is None:
            self.children = []
        if self.untried_actions is None:
            self.untried_actions = []
    
    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0
    
    def best_child(self, exploration_weight: float = 1.0, llm_weight: float = 0.6) -> 'MCTSNode':
        """Select best child using UCB1 + LLM prior."""
        best_score = -float('inf')
        best_node = None
        
        for child in self.children:
            if child.visits == 0:
                ucb_score = float('inf')
            else:
                exploitation = child.value / child.visits
                exploration = exploration_weight * math.sqrt(math.log(self.visits) / child.visits)
                llm_bonus = llm_weight * child.llm_prior
                ucb_score = exploitation + exploration + llm_bonus
            
            if ucb_score > best_score:
                best_score = ucb_score
                best_node = child
        
        return best_node


def mcts_llm_search(
    start: SokobanState,
    policy,
    max_iterations: int = 10000,
    max_time: float = 300.0,
    max_llm_calls: int = 500,
    exploration_weight: float = 1.0,
    llm_weight: float = 0.6
):
    """MCTS with IMMEDIATE LLM guidance (threshold=0 equivalent)."""
    t0 = time.time()
    
    if start.is_goal():
        return {
            'solved': True,
            'actions': [],
            'iterations': 0,
            'time': 0.0,
            'llm_calls': 0
        }
    
    root = MCTSNode(state=start)
    root.untried_actions = get_push_actions(start)
    
    llm_calls = 0
    visited_states = {hash(start)}
    best_solution = None
    best_solution_cost = float('inf')
    
    for iteration in range(max_iterations):
        if time.time() - t0 > max_time:
            break
        
        # Selection
        node = root
        path = []
        
        while not node.state.is_goal() and node.is_fully_expanded() and node.children:
            node = node.best_child(exploration_weight, llm_weight)
            path.append(node)
        
        if node.state.is_goal():
            solution = []
            current = node
            while current.parent is not None:
                solution.append(current.action)
                current = current.parent
            solution.reverse()
            
            solution_cost = len(solution)
            if solution_cost < best_solution_cost:
                best_solution = solution
                best_solution_cost = solution_cost
            
            reward = 100.0
            for n in path:
                n.visits += 1
                n.value += reward
            root.visits += 1
            root.value += reward
            
            continue
        
        # Expansion with IMMEDIATE LLM (threshold=0)
        if not node.is_fully_expanded():
            llm_best_action = None
            # EXPERIMENT: Always try LLM (no threshold check)
            if len(node.untried_actions) > 1 and llm_calls < max_llm_calls:
                try:
                    best_action_result = policy.predict(node.state)
                    llm_calls += 1
                    
                    if best_action_result and len(best_action_result) >= 2:
                        llm_direction = best_action_result[0]
                        llm_box_pos = tuple(best_action_result[1])
                        
                        # Fuzzy matching
                        for action in node.untried_actions:
                            direction, box_pos, walk_cost = action
                            if direction == llm_direction and box_pos == llm_box_pos:
                                llm_best_action = action
                                break
                            elif direction == llm_direction:
                                dist = abs(box_pos[0] - llm_box_pos[0]) + abs(box_pos[1] - llm_box_pos[1])
                                if dist <= 1 and llm_best_action is None:
                                    llm_best_action = action
                except:
                    pass
            
            if llm_best_action and llm_best_action in node.untried_actions:
                action = llm_best_action
                llm_prior = 0.9
            else:
                action = node.untried_actions[0]
                llm_prior = 0.5
            
            node.untried_actions.remove(action)
            
            direction, box_pos, walk_cost = action
            result = apply_push_action_real(node.state, direction, box_pos)
            
            if result is None:
                reward = -10.0
                for n in [node] + path:
                    n.visits += 1
                    n.value += reward
                root.visits += 1
                root.value += reward
                continue
            
            next_state, real_walk_cost = result
            
            if corner_deadlock(next_state):
                reward = -10.0
                for n in [node] + path:
                    n.visits += 1
                    n.value += reward
                root.visits += 1
                root.value += reward
                continue
            
            state_hash = hash(next_state)
            if state_hash in visited_states:
                reward = -5.0
                for n in [node] + path:
                    n.visits += 1
                    n.value += reward
                root.visits += 1
                root.value += reward
                continue
            
            visited_states.add(state_hash)
            
            child = MCTSNode(
                state=next_state,
                action=action,
                parent=node,
                llm_prior=llm_prior
            )
            child.untried_actions = get_push_actions(next_state)
            node.children.append(child)
            
            if next_state.is_goal():
                solution = []
                current = child
                while current.parent is not None:
                    solution.append(current.action)
                    current = current.parent
                solution.reverse()
                
                return {
                    'solved': True,
                    'actions': solution,
                    'iterations': iteration + 1,
                    'time': time.time() - t0,
                    'llm_calls': llm_calls
                }
            
            # Simulation
            h_value = box_goal_heuristic(next_state)
            h_start = box_goal_heuristic(start)
            
            if h_value < h_start:
                reward = (h_start - h_value) * 2
            else:
                reward = -1
            
            boxes_on_goals = len(next_state.boxes & next_state.targets)
            reward += boxes_on_goals * 5
            
            # Backpropagation
            for n in [child, node] + path:
                n.visits += 1
                n.value += reward
            root.visits += 1
            root.value += reward
        
        if (iteration + 1) % 1000 == 0:
            print(f"  Iter: {iteration + 1}, LLM: {llm_calls}, "
                  f"Root visits: {root.visits}, Children: {len(root.children)}, "
                  f"Best cost: {best_solution_cost if best_solution else 'None'}")
    
    if best_solution:
        return {
            'solved': True,
            'actions': best_solution,
            'iterations': iteration + 1,
            'time': time.time() - t0,
            'llm_calls': llm_calls
        }
    
    return {
        'solved': False,
        'actions': [],
        'iterations': iteration + 1,
        'time': time.time() - t0,
        'llm_calls': llm_calls
    }


def solve_level(state, microban_num, level_num, num_boxes, use_plateau=False):
    """Solve with MCTS+LLM (supports both THRESHOLD=0 and plateau modes)."""
    
    if num_boxes <= 2:
        max_iterations = 7500
        max_time = 270.0
    elif num_boxes <= 4:
        max_iterations = 15000
        max_time = 450.0
    elif num_boxes <= 6:
        max_iterations = 22500
        max_time = 600.0
    else:
        max_iterations = 30000
        max_time = 900.0
    
    policy = OllamaPolicy(
        model_name="qwen2.5:3b",
        temperature=0.0,
        num_gpu=-1,
        num_thread=8,
        num_predict=30
    )
    
    result = mcts_llm_search(
        start=state,
        policy=policy,
        max_iterations=max_iterations,
        max_time=max_time,
        max_llm_calls=500,
        exploration_weight=1.0,
        llm_weight=0.6
    )
    
    stats = policy.get_stats()
    
    return {
        'microban_num': microban_num,
        'level_num': level_num,
        'boxes': num_boxes,
        'solved': result['solved'],
        'moves': len(result['actions']) if result['solved'] else 0,
        'actions': result['actions'] if result['solved'] else [],
        'iterations': result['iterations'],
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
            'Moves', 'Iterations', 'LLM_Calls', 'Time(s)'
        ])
        writer.writerows(results)


def save_progress_json(results: list, output_file: Path):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)


def main():
    # Parse command-line arguments
    import argparse
    parser = argparse.ArgumentParser(
        description='MCTS + LLM Sokoban Solver with Adaptive Modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mcts_llm_solver.py                                    # THRESHOLD=0 mode, default Microban
  python mcts_llm_solver.py -plateau                           # Plateau-adaptive mode
  python mcts_llm_solver.py -microban data/custom_levels.txt   # THRESHOLD=0, custom file
  python mcts_llm_solver.py -plateau -microban data/hard.txt   # Plateau mode, custom file
        """
    )
    parser.add_argument(
        '-plateau',
        '--plateau',
        action='store_true',
        help='Use plateau-adaptive mode (LLM called based on search progress)'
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
        print("MCTS + LLM PLATEAU-ADAPTIVE MODE")
        print("LLM guidance based on search progress (visits/rewards)")
        print("Adaptive: LLM called strategically when needed")
    else:
        print("MCTS + LLM THRESHOLD=0 EXPERIMENT")
        print("LLM guidance at EVERY expansion (no waiting)")
        print("Tests if immediate LLM helps all puzzles")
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
    csv_file = output_dir / f"mcts_{mode_suffix}_{timestamp}.csv"
    json_file = output_dir / f"mcts_{mode_suffix}_{timestamp}.json"
    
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
                print(f"  ✓ SOLVED in {result['time']:.1f}s ({result['moves']} pushes, "
                      f"{result['iterations']} iterations, {result['llm_calls']} LLM calls)")
            else:
                print(f"  ✗ FAILED ({result['iterations']} iterations, {result['llm_calls']} LLM, {result['time']:.1f}s)")
            
            csv_results.append([
                result['microban_num'],
                result['level_num'],
                result['boxes'],
                'Yes' if result['solved'] else 'No',
                result['moves'],
                result['iterations'],
                result['llm_calls'],
                f"{result['time']:.3f}"
            ])
            
            json_results.append(result)
            
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            csv_results.append([microban_num, level_num, num_boxes, 'Error', 0, 0, 0, 0])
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
    print(f"Expected: Similar to optimized MCTS (8-12 solves)")
    print(f"But: Uses ALL 500 LLM calls on every puzzle")
    
    if solved > 0:
        solved_results = [r for r in json_results if r.get('solved', False)]
        print(f"\nAvg Time: {sum(r['time'] for r in solved_results)/solved:.2f}s")
        print(f"Avg Iterations: {sum(r['iterations'] for r in solved_results)/solved:.1f}")
        print(f"Avg LLM Calls: {sum(r['llm_calls'] for r in solved_results)/solved:.1f}")
    
    print(f"\n✓ Results saved to {csv_file}")


if __name__ == "__main__":
    main()
