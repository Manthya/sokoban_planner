"""Breadth-First Search algorithm for Sokoban."""

from __future__ import annotations
from collections import deque
import time
from dataclasses import dataclass
from typing import List, Set

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


@dataclass
class BFSResult:
    solved: bool
    solution: List[str]
    expansions: int
    time_sec: float
    final_state: SokobanState


def bfs_search(
    start: SokobanState,
    max_expansions: int = 100000,
    prune_deadlocks: bool = True
) -> BFSResult:
    """
    Breadth-First Search for Sokoban.
    
    BFS guarantees finding the shortest solution (in terms of number of moves),
    but can be memory-intensive and slow for complex puzzles.
    
    Args:
        start: Initial state
        max_expansions: Maximum number of nodes to expand
        prune_deadlocks: Whether to prune deadlock states
    
    Returns:
        BFSResult with solution if found
    """
    t0 = time.time()
    
    if start.is_goal():
        return BFSResult(True, [], 0, 0.0, start)
    
    # Queue: (state, path)
    queue = deque([(start, [])])
    visited: Set[int] = {hash(start)}
    expansions = 0
    
    while queue and expansions < max_expansions:
        current, path = queue.popleft()
        expansions += 1
        
        # Try all legal actions
        for action in legal_actions(current):
            next_state = step(current, action)
            if next_state is None:
                continue
            
            # Prune deadlocks
            if prune_deadlocks and corner_deadlock(next_state):
                continue
            
            state_hash = hash(next_state)
            if state_hash in visited:
                continue
            
            visited.add(state_hash)
            new_path = path + [action]
            
            # Check goal
            if next_state.is_goal():
                return BFSResult(
                    True, 
                    new_path, 
                    expansions, 
                    time.time() - t0, 
                    next_state
                )
            
            # Add to queue
            queue.append((next_state, new_path))
    
    # Failed to find solution
    final = start if not queue else queue[0][0]
    return BFSResult(False, [], expansions, time.time() - t0, final)


def bidirectional_bfs(
    start: SokobanState,
    max_expansions: int = 100000,
    prune_deadlocks: bool = True
) -> BFSResult:
    """
    Bidirectional BFS - search from both start and goal.
    
    Note: For Sokoban, we can't easily search backward from goal state
    since there may be multiple initial configurations that lead to the
    same goal. This is a simplified version that still searches forward
    but with improved pruning.
    
    Args:
        start: Initial state
        max_expansions: Maximum number of nodes to expand
        prune_deadlocks: Whether to prune deadlock states
    """
    # For now, just use regular BFS
    # A true bidirectional search would need to handle the reverse problem
    return bfs_search(start, max_expansions, prune_deadlocks)


def iterative_deepening_search(
    start: SokobanState,
    max_depth: int = 100,
    prune_deadlocks: bool = True
) -> BFSResult:
    """
    Iterative Deepening Search - memory-efficient alternative to BFS.
    
    Performs depth-limited DFS with increasing depth limits.
    Combines space efficiency of DFS with optimality of BFS.
    
    Args:
        start: Initial state
        max_depth: Maximum depth to search
        prune_deadlocks: Whether to prune deadlock states
    """
    t0 = time.time()
    total_expansions = 0
    
    if start.is_goal():
        return BFSResult(True, [], 0, 0.0, start)
    
    def depth_limited_dfs(state, path, depth_limit, visited):
        nonlocal total_expansions
        
        if depth_limit == 0:
            return None
        
        total_expansions += 1
        
        for action in legal_actions(state):
            next_state = step(state, action)
            if next_state is None:
                continue
            
            if prune_deadlocks and corner_deadlock(next_state):
                continue
            
            state_hash = hash(next_state)
            if state_hash in visited:
                continue
            
            visited.add(state_hash)
            new_path = path + [action]
            
            if next_state.is_goal():
                return new_path
            
            result = depth_limited_dfs(next_state, new_path, depth_limit - 1, visited)
            if result is not None:
                return result
            
            visited.remove(state_hash)
        
        return None
    
    # Iteratively increase depth
    for depth in range(1, max_depth + 1):
        visited = {hash(start)}
        solution = depth_limited_dfs(start, [], depth, visited)
        
        if solution is not None:
            return BFSResult(
                True, 
                solution, 
                total_expansions, 
                time.time() - t0, 
                start
            )
    
    return BFSResult(False, [], total_expansions, time.time() - t0, start)
