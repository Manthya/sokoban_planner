"""Monte Carlo Tree Search for Sokoban."""

from __future__ import annotations
import time
import math
import random
from dataclasses import dataclass
from typing import List, Optional

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


@dataclass
class MCTSResult:
    solved: bool
    solution: List[str]
    expansions: int
    simulations: int
    time_sec: float
    final_state: SokobanState


class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(self, state: SokobanState, parent: Optional['MCTSNode'] = None, action: Optional[str] = None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: List[MCTSNode] = []
        self.visits = 0
        self.value = 0.0
        self.untried_actions = legal_actions(state)
        random.shuffle(self.untried_actions)
    
    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0
    
    def is_terminal(self) -> bool:
        return self.state.is_goal() or len(legal_actions(self.state)) == 0
    
    def best_child(self, c_param: float = 1.414) -> 'MCTSNode':
        """Select best child using UCB1 formula."""
        choices_weights = []
        for child in self.children:
            if child.visits == 0:
                return child
            exploit = child.value / child.visits
            explore = c_param * math.sqrt(math.log(self.visits) / child.visits)
            choices_weights.append(exploit + explore)
        
        return self.children[choices_weights.index(max(choices_weights))]
    
    def expand(self) -> Optional['MCTSNode']:
        """Expand node by trying an untried action."""
        if not self.untried_actions:
            return None
        
        action = self.untried_actions.pop()
        next_state = step(self.state, action)
        
        if next_state is None:
            return self.expand() if self.untried_actions else None
        
        child_node = MCTSNode(next_state, parent=self, action=action)
        self.children.append(child_node)
        return child_node
    
    def get_path(self) -> List[str]:
        """Get path from root to this node."""
        path = []
        node = self
        while node.parent is not None:
            path.append(node.action)
            node = node.parent
        return list(reversed(path))


def mcts_search(
    start: SokobanState,
    max_simulations: int = 10000,
    max_depth: int = 100,
    c_param: float = 1.414,
    prune_deadlocks: bool = True,
    seed: int = 42
) -> MCTSResult:
    """
    Monte Carlo Tree Search for Sokoban.
    
    Args:
        start: Initial state
        max_simulations: Maximum number of simulations to run
        max_depth: Maximum depth for rollouts
        c_param: Exploration parameter for UCB1
        prune_deadlocks: Whether to prune deadlock states
        seed: Random seed for reproducibility
    
    Returns:
        MCTSResult with solution if found
    """
    random.seed(seed)
    t0 = time.time()
    
    if start.is_goal():
        return MCTSResult(True, [], 0, 0, 0.0, start)
    
    root = MCTSNode(start)
    expansions = 0
    
    for simulation in range(max_simulations):
        node = root
        
        # Selection: traverse tree using UCB1
        while not node.is_terminal() and node.is_fully_expanded():
            node = node.best_child(c_param)
        
        # Expansion: add a new child
        if not node.is_terminal() and not node.is_fully_expanded():
            node = node.expand()
            if node is None:
                continue
            expansions += 1
        
        # Check if we found goal during expansion
        if node.state.is_goal():
            return MCTSResult(
                True,
                node.get_path(),
                expansions,
                simulation + 1,
                time.time() - t0,
                node.state
            )
        
        # Simulation: random rollout from current node
        reward = simulate_random_rollout(node.state, max_depth, prune_deadlocks)
        
        # Backpropagation: update values back to root
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent
    
    # Find best path (most visited child from root)
    if root.children:
        best_node = max(root.children, key=lambda n: n.visits)
        return MCTSResult(
            False,
            best_node.get_path(),
            expansions,
            max_simulations,
            time.time() - t0,
            best_node.state
        )
    
    return MCTSResult(False, [], expansions, max_simulations, time.time() - t0, start)


def simulate_random_rollout(
    state: SokobanState,
    max_depth: int,
    prune_deadlocks: bool = True
) -> float:
    """
    Perform a random rollout from the given state.
    
    Returns:
        Reward (1.0 for goal, 0.0 otherwise, with small bonuses for progress)
    """
    current = state
    depth = 0
    
    while depth < max_depth:
        if current.is_goal():
            # Found goal - high reward, bonus for finding it quickly
            return 1.0 + (max_depth - depth) / max_depth
        
        actions = legal_actions(current)
        if not actions:
            break
        
        # Random action
        action = random.choice(actions)
        next_state = step(current, action)
        
        if next_state is None:
            break
        
        if prune_deadlocks and corner_deadlock(next_state):
            break
        
        current = next_state
        depth += 1
    
    # Didn't reach goal - small reward based on heuristic
    # Count boxes on goals
    boxes_on_goals = len(current.boxes & current.targets)
    total_boxes = len(current.boxes)
    
    if total_boxes > 0:
        return boxes_on_goals / total_boxes * 0.5
    
    return 0.0
