"""
LLM-First Search (LFS) for Sokoban
Based on "LLM-First Search: Self-Guided Exploration of the Solution Space"
Implements proper 3-query approach: explore decision, node value, children values
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from typing import List, Optional, Set, Dict, Any

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


@dataclass
class LFSResult:
    solved: bool
    solution: List[str]
    expansions: int
    explorations: int  # Number of times we backtracked
    simulations: int   # Total LLM calls
    time_sec: float
    final_state: SokobanState


class PathNode:
    """Node in the LFS search tree."""
    
    def __init__(self, state: SokobanState, parent: Optional['PathNode'] = None, action: Optional[str] = None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children: Dict[str, PathNode] = {}  # action -> child node
        self.value: Optional[float] = None
        self.expanded = False
        self.untried_actions: List[str] = []
        self.visit_count = 0  # Track how many times we've visited this node
    
    def expand(self) -> None:
        """Expand node by generating all legal child nodes."""
        if self.expanded:
            return
        
        actions = legal_actions(self.state)
        for action in actions:
            next_state = step(self.state, action)
            if next_state is not None and not corner_deadlock(next_state):
                child = PathNode(next_state, parent=self, action=action)
                self.children[action] = child
                self.untried_actions.append(action)
        
        self.expanded = True
    
    def get_path(self) -> List[str]:
        """Get action sequence from root to this node."""
        path = []
        node = self
        while node.parent is not None:
            path.append(node.action)
            node = node.parent
        return list(reversed(path))
    
    def is_terminal(self) -> bool:
        """Check if this is a terminal node (goal or no legal moves)."""
        return self.state.is_goal() or (self.expanded and len(self.children) == 0)


class Explorer:
    """Manages the search tree and frontier nodes."""
    
    def __init__(self, root: PathNode):
        self.root = root
        self.current_path: List[PathNode] = [root]
        self.frontier_nodes: List[PathNode] = []
        self._expanded_count = 0
        self._visited_states: Set[int] = set()  # Track visited state hashes
        self._stuck_threshold = 5  # If we revisit a state this many times, we're stuck
    
    def add_to_frontier(self, node: PathNode) -> None:
        """Add node to frontier for potential exploration."""
        if node not in self.frontier_nodes and not node.is_terminal():
            self.frontier_nodes.append(node)
    
    def remove_from_frontier(self, node: PathNode) -> None:
        """Remove node from frontier."""
        if node in self.frontier_nodes:
            self.frontier_nodes.remove(node)
    
    def get_frontier_nodes_with_values(self) -> List[PathNode]:
        """Get frontier nodes that have been valued."""
        return [n for n in self.frontier_nodes if n.value is not None]
    
    def expanded_nodes_count(self) -> int:
        """Get count of expanded nodes."""
        return self._expanded_count
    
    def record_expansion(self) -> None:
        """Record that a node was expanded."""
        self._expanded_count += 1
    
    def is_visited(self, state: SokobanState) -> bool:
        """Check if state has been visited before."""
        return hash(state) in self._visited_states
    
    def mark_visited(self, state: SokobanState) -> None:
        """Mark state as visited."""
        self._visited_states.add(hash(state))


def lfs_search(
    start: SokobanState,
    policy,
    max_iterations: int = 10000,
    max_depth: int = 100,
    prune_deadlocks: bool = True
) -> LFSResult:
    """
    LLM-First Search for Sokoban.
    
    The LLM controls the search by deciding whether to explore new paths
    or continue with the current one, and by valuing different states.
    
    Uses 1-step LLM query combining all decisions for efficiency.
    
    Args:
        start: Initial state
        policy: LLM policy that returns structured decisions
        max_iterations: Maximum number of search steps
        max_depth: Maximum solution depth
        prune_deadlocks: Whether to prune corner deadlocks
    
    Returns:
        LFSResult with solution if found
    """
    t0 = time.time()
    
    if start.is_goal():
        return LFSResult(True, [], 0, 0, 0, 0.0, start)
    
    # Initialize tree
    root = PathNode(start)
    root.expand()
    explorer = Explorer(root)
    explorer.record_expansion()
    
    current_node = root
    explorations = 0  # Backtrack count
    llm_calls = 0
    steps_since_last_explore = 0
    last_box_progress = 0.0
    
    # Mark initial state as visited
    explorer.mark_visited(current_node.state)
    
    for iteration in range(max_iterations):
        # Check if current path is terminal
        if current_node.is_terminal():
            if current_node.state.is_goal():
                return LFSResult(
                    True,
                    current_node.get_path(),
                    explorer.expanded_nodes_count(),
                    explorations,
                    llm_calls,
                    time.time() - t0,
                    current_node.state
                )
            # Dead end, must explore
            should_explore = True
        else:
            # QUERY 1: Ask LLM "Should I explore or continue?"
            should_explore = False
            if explorer.frontier_nodes:
                current_path = current_node.get_path()
                legal = legal_actions(current_node.state)
                should_explore, explore_conf = policy.query_should_explore(current_path, legal)
                llm_calls += 1
        
        # Process decision
        if should_explore and explorer.frontier_nodes:
            # Backtrack: explore a different path
            explorations += 1
            
            # QUERY 2: Value all unvalued frontier nodes
            for node in explorer.frontier_nodes:
                if node.value is None:
                    node_value, reasoning = policy.query_state_value(node.state)
                    llm_calls += 1
                    node.value = node_value
            
            # Select highest-valued frontier node
            valued_nodes = explorer.get_frontier_nodes_with_values()
            if valued_nodes:
                current_node = max(valued_nodes, key=lambda n: n.value)
                explorer.remove_from_frontier(current_node)
                
                # Expand if needed
                if not current_node.expanded:
                    current_node.expand()
                    explorer.record_expansion()
                
                # QUERY 3: Value ALL children of selected node
                if current_node.children:
                    for action, child in current_node.children.items():
                        child_value, _ = policy.query_state_value(child.state)
                        llm_calls += 1
                        child.value = child_value
            else:
                # No valued frontier nodes, stop
                break
        else:
            # Continue: select best child from current node
            if not current_node.children:
                # No children, must explore
                if explorer.frontier_nodes:
                    continue
                else:
                    break
            
            # Ensure all children have values
            unvalued_children = [c for c in current_node.children.values() if c.value is None]
            if unvalued_children:
                # QUERY 3: Value any unvalued children
                for child in unvalued_children:
                    child_value, _ = policy.query_state_value(child.state)
                    llm_calls += 1
                    child.value = child_value
            
            # Select child with HIGHEST value
            best_child = max(current_node.children.values(), key=lambda c: c.value if c.value is not None else 0.0)
            
            # Add siblings to frontier (for future exploration)
            for action, child in current_node.children.items():
                if child != best_child:
                    explorer.add_to_frontier(child)
            
            # Move to selected child
            current_node = best_child
            
            # Expand if needed
            if not current_node.expanded:
                current_node.expand()
                explorer.record_expansion()
        
        # Check max depth
        if len(current_node.get_path()) >= max_depth:
            if explorer.frontier_nodes:
                continue
            else:
                break
    
    # Search failed
    return LFSResult(
        False,
        current_node.get_path() if current_node else [],
        explorer.expanded_nodes_count(),
        explorations,
        llm_calls,
        time.time() - t0,
        current_node.state if current_node else start
    )
