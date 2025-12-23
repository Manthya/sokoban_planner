"""A* search algorithm for Sokoban."""

from __future__ import annotations
import heapq
import time
from dataclasses import dataclass
from typing import List, Optional, Set

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


@dataclass
class AStarResult:
    solved: bool
    solution: List[str]
    expansions: int
    time_sec: float
    final_state: SokobanState


def manhattan_distance(pos1, pos2):
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def box_goal_heuristic(state: SokobanState) -> float:
    """
    Heuristic: Sum of minimum distances from each box to nearest goal.
    Admissible for A*.
    """
    total = 0.0
    for box in state.boxes:
        min_dist = float('inf')
        for goal in state.targets:
            dist = manhattan_distance(box, goal)
            min_dist = min(min_dist, dist)
        total += min_dist
    return total


def astar_search(
    start: SokobanState,
    max_expansions: int = 100000,
    prune_deadlocks: bool = True,
    heuristic=None
) -> AStarResult:
    """
    A* search for Sokoban.
    
    Args:
        start: Initial state
        max_expansions: Maximum number of nodes to expand
        prune_deadlocks: Whether to prune deadlock states
        heuristic: Heuristic function (default: box_goal_heuristic)
    
    Returns:
        AStarResult with solution if found
    """
    if heuristic is None:
        heuristic = box_goal_heuristic
    
    t0 = time.time()
    
    if start.is_goal():
        return AStarResult(True, [], 0, 0.0, start)
    
    # Priority queue: (f_score, counter, g_score, state, path)
    counter = 0
    g_score = 0
    h_score = heuristic(start)
    f_score = g_score + h_score
    
    open_set = [(f_score, counter, g_score, start, [])]
    visited: Set[int] = set()
    expansions = 0
    
    while open_set and expansions < max_expansions:
        _, _, g, current, path = heapq.heappop(open_set)
        
        # Skip if already visited
        state_hash = hash(current)
        if state_hash in visited:
            continue
        visited.add(state_hash)
        
        expansions += 1
        
        # Try all legal actions
        for action in legal_actions(current):
            next_state = step(current, action)
            if next_state is None:
                continue
            
            # Prune deadlocks
            if prune_deadlocks and corner_deadlock(next_state):
                continue
            
            next_hash = hash(next_state)
            if next_hash in visited:
                continue
            
            new_path = path + [action]
            new_g = g + 1  # Each move costs 1
            
            # Check goal
            if next_state.is_goal():
                return AStarResult(
                    True, 
                    new_path, 
                    expansions, 
                    time.time() - t0, 
                    next_state
                )
            
            # Add to open set
            new_h = heuristic(next_state)
            new_f = new_g + new_h
            counter += 1
            heapq.heappush(open_set, (new_f, counter, new_g, next_state, new_path))
    
    # Failed to find solution
    final = start if not open_set else open_set[0][3]
    return AStarResult(False, [], expansions, time.time() - t0, final)


def astar_search_weighted(
    start: SokobanState,
    weight: float = 1.5,
    max_expansions: int = 100000,
    prune_deadlocks: bool = True,
    heuristic=None
) -> AStarResult:
    """
    Weighted A* search (WA*) - trades optimality for speed.
    
    Uses f(n) = g(n) + weight * h(n)
    weight > 1 makes search greedy, faster but less optimal
    weight = 1 is standard A*
    
    Args:
        start: Initial state
        weight: Heuristic weight (> 1 for faster, less optimal search)
        max_expansions: Maximum number of nodes to expand
        prune_deadlocks: Whether to prune deadlock states
        heuristic: Heuristic function
    """
    if heuristic is None:
        heuristic = box_goal_heuristic
    
    t0 = time.time()
    
    if start.is_goal():
        return AStarResult(True, [], 0, 0.0, start)
    
    counter = 0
    g_score = 0
    h_score = heuristic(start)
    f_score = g_score + weight * h_score  # Weighted!
    
    open_set = [(f_score, counter, g_score, start, [])]
    visited: Set[int] = set()
    expansions = 0
    
    while open_set and expansions < max_expansions:
        _, _, g, current, path = heapq.heappop(open_set)
        
        state_hash = hash(current)
        if state_hash in visited:
            continue
        visited.add(state_hash)
        
        expansions += 1
        
        for action in legal_actions(current):
            next_state = step(current, action)
            if next_state is None:
                continue
            
            if prune_deadlocks and corner_deadlock(next_state):
                continue
            
            next_hash = hash(next_state)
            if next_hash in visited:
                continue
            
            new_path = path + [action]
            new_g = g + 1
            
            if next_state.is_goal():
                return AStarResult(
                    True, 
                    new_path, 
                    expansions, 
                    time.time() - t0, 
                    next_state
                )
            
            new_h = heuristic(next_state)
            new_f = new_g + weight * new_h  # Weighted!
            counter += 1
            heapq.heappush(open_set, (new_f, counter, new_g, next_state, new_path))
    
    final = start if not open_set else open_set[0][3]
    return AStarResult(False, [], expansions, time.time() - t0, final)
