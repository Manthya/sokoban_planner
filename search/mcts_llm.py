"""Monte Carlo Tree Search with LLM-guided rollouts for Sokoban."""

from __future__ import annotations
import time
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


def manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def state_heuristic(state: SokobanState) -> float:
    """Calculate heuristic value: sum of box-to-nearest-goal distances."""
    total = 0.0
    for box in state.boxes:
        min_dist = float('inf')
        for goal in state.targets:
            dist = manhattan_distance(box, goal)
            min_dist = min(min_dist, dist)
        total += min_dist
    return total


@dataclass
class MCTSResult:
    solved: bool
    solution: List[str]
    expansions: int
    simulations: int
    time_sec: float
    final_state: SokobanState


class MCTSNode:
    """Node in the MCTS tree with LLM-guided expansion."""
    
    def __init__(self, state: SokobanState, parent: Optional['MCTSNode'] = None, action: Optional[str] = None, policy=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: List[MCTSNode] = []
        self.visits = 0
        self.value = 0.0
        self.policy = policy
        self.untried_actions = legal_actions(state)
        
        # LLM-guided action ordering for smarter expansion
        if self.policy and self.untried_actions:
            try:
                # Get LLM's preferred action to try it first
                preferred_action, _ = self.policy.predict(state)
                if preferred_action in self.untried_actions:
                    self.untried_actions.remove(preferred_action)
                    self.untried_actions.insert(0, preferred_action)
            except:
                random.shuffle(self.untried_actions)
        else:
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
        """Expand node by trying an untried action (LLM-prioritized)."""
        if not self.untried_actions:
            return None
        
        # Pop first action (already LLM-ordered in __init__)
        action = self.untried_actions.pop(0)
        next_state = step(self.state, action)
        
        if next_state is None:
            return self.expand() if self.untried_actions else None
        
        child_node = MCTSNode(next_state, parent=self, action=action, policy=self.policy)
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


def mcts_search_llm(
    start: SokobanState,
    policy,
    max_simulations: int = 10000,
    max_depth: int = 100,
    c_param: float = 1.414,
    prune_deadlocks: bool = True,
    seed: int = 42,
    llm_steps: int = 3
) -> MCTSResult:
    """
    Monte Carlo Tree Search for Sokoban with LLM-guided rollouts.
    
    Args:
        start: Initial state
        policy: LLM policy for guided rollouts
        max_simulations: Maximum number of simulations to run
        max_depth: Maximum depth for rollouts
        c_param: Exploration parameter for UCB1
        prune_deadlocks: Whether to prune deadlock states
        seed: Random seed for reproducibility
        llm_steps: Number of LLM-guided steps per rollout (then switches to random)
    
    Returns:
        MCTSResult with solution if found
    """
    random.seed(seed)
    t0 = time.time()
    
    if start.is_goal():
        return MCTSResult(True, [], 0, 0, 0.0, start)
    
    root = MCTSNode(start, policy=policy)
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
        
        # Simulation: LLM-guided rollout from current node
        reward = simulate_llm_rollout(node.state, policy, max_depth, prune_deadlocks, llm_steps)
        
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


def simulate_llm_rollout(
    state: SokobanState,
    policy,
    max_depth: int,
    prune_deadlocks: bool = True,
    llm_steps: int = 3
) -> float:
    """
    Perform a hybrid rollout: LLM-guided for first few steps, then random.
    Uses improved reward function based on heuristic progress.
    
    Args:
        state: Current state to rollout from
        policy: LLM policy to guide action selection
        max_depth: Maximum rollout depth
        prune_deadlocks: Whether to stop on deadlocks
        llm_steps: Number of initial steps to use LLM guidance (then switch to random)
    
    Returns:
        Reward (1.0 for goal, 0.0-0.8 based on heuristic improvement)
    """
    initial_heuristic = state_heuristic(state)
    current = state
    depth = 0
    best_heuristic = initial_heuristic
    
    while depth < max_depth:
        if current.is_goal():
            # Found goal - maximum reward with speed bonus
            return 1.0 + (max_depth - depth) / max_depth
        
        actions = legal_actions(current)
        if not actions:
            break
        
        # Use LLM guidance only for first few steps, then random
        if depth < llm_steps:
            action, confidence = policy.predict(current)
            # If LLM returns invalid action or None, fall back to random
            if action not in actions:
                action = random.choice(actions)
        else:
            # Random action for efficiency
            action = random.choice(actions)
        
        next_state = step(current, action)
        
        if next_state is None:
            break
        
        if prune_deadlocks and corner_deadlock(next_state):
            break
        
        current = next_state
        depth += 1
        
        # Track best heuristic reached
        current_h = state_heuristic(current)
        if current_h < best_heuristic:
            best_heuristic = current_h
    
    # Reward based on heuristic improvement
    if initial_heuristic > 0:
        improvement_ratio = (initial_heuristic - best_heuristic) / initial_heuristic
        # Scale to 0.0-0.8 range (reserve 1.0+ for actual goal)
        reward = max(0.0, min(0.8, improvement_ratio))
    else:
        reward = 0.0
    
    # Additional bonus for boxes on goals
    boxes_on_goals = len(current.boxes & current.targets)
    total_boxes = len(current.boxes)
    if total_boxes > 0:
        reward += (boxes_on_goals / total_boxes) * 0.2
    
    return reward
