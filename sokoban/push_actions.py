"""
Push-macro actions for Sokoban.
Instead of U/D/L/R walking, generate only meaningful push actions.
This massively reduces branching factor.
"""

from typing import List, Tuple, Set
from sokoban.state import SokobanState
from sokoban.simulator import step


def flood_fill_reachable(state: SokobanState) -> Set[Tuple[int, int]]:
    """
    Get all positions reachable by player without moving boxes.
    Uses BFS flood fill.
    """
    reachable = set()
    queue = [state.player]
    reachable.add(state.player)
    
    while queue:
        pos = queue.pop(0)
        r, c = pos
        
        # Try all 4 directions
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_pos = (r + dr, c + dc)
            
            # Check bounds
            if not (0 <= new_pos[0] < state.rows and 0 <= new_pos[1] < state.cols):
                continue
            
            # Check not wall, not box, not visited
            if (new_pos not in state.walls and 
                new_pos not in state.boxes and 
                new_pos not in reachable):
                reachable.add(new_pos)
                queue.append(new_pos)
    
    return reachable


def get_push_actions(state: SokobanState) -> List[Tuple[str, Tuple[int, int], int]]:
    """
    Get all valid push-macro actions.
    
    Returns: List of (direction, box_position, walk_cost)
    - direction: U/D/L/R (which way to push the box)
    - box_position: which box to push
    - walk_cost: number of steps to reach push position
    """
    reachable = flood_fill_reachable(state)
    push_actions = []
    
    for box in state.boxes:
        br, bc = box
        
        # Try pushing in each direction
        for direction, (dr, dc) in [('U', (-1, 0)), ('D', (1, 0)), 
                                      ('L', (0, -1)), ('R', (0, 1))]:
            # Position player needs to be to push
            player_pos = (br - dr, bc - dc)
            
            # Position box will move to
            new_box_pos = (br + dr, bc + dc)
            
            # Check if player can reach push position
            if player_pos not in reachable:
                continue
            
            # Check if new box position is valid
            if not (0 <= new_box_pos[0] < state.rows and 
                    0 <= new_box_pos[1] < state.cols):
                continue
            
            if new_box_pos in state.walls or new_box_pos in state.boxes:
                continue
            
            # Calculate walk cost (Manhattan distance as approximation)
            walk_cost = abs(state.player[0] - player_pos[0]) + abs(state.player[1] - player_pos[1])
            
            push_actions.append((direction, box, walk_cost))
    
    return push_actions


def apply_push_action(state: SokobanState, direction: str, box_pos: Tuple[int, int]) -> SokobanState:
    """
    Apply a push action to a state (TELEPORTING VERSION - for backward compatibility).
    
    WARNING: This function TELEPORTS the player! 
    For accurate search that matches real Sokoban dynamics, use apply_push_action_real() instead.
    
    Returns new state after walking to push position and pushing.
    """
    # Direction deltas
    deltas = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
    dr, dc = deltas[direction]
    
    # Position player needs to be
    br, bc = box_pos
    player_target = (br - dr, bc - dc)
    
    # New box position
    new_box_pos = (br + dr, bc + dc)
    
    # Create new state
    new_boxes = (state.boxes - {box_pos}) | {new_box_pos}
    
    return SokobanState(
        rows=state.rows,
        cols=state.cols,
        walls=state.walls,
        boxes=new_boxes,
        targets=state.targets,
        player=new_box_pos  # Player ends up where box was
    )


def apply_push_action_real(state: SokobanState, direction: str, box_pos: Tuple[int, int]):
    """
    Real push macro: actually walks player to push position using BFS, then executes push.
    Returns (next_state, walk_cost) if successful, None otherwise.
    
    This ensures the solver searches in the same transition system as real Sokoban moves.
    Use this for solvers that need executable solutions.
    """
    from collections import deque
    
    dir_map = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    
    if direction not in dir_map:
        return None
    
    dr, dc = dir_map[direction]
    box_pos = tuple(box_pos)
    push_from = (box_pos[0] - dr, box_pos[1] - dc)
    
    # Check if box exists
    if box_pos not in state.boxes:
        return None
    
    # Check if push_from is reachable
    reachable = flood_fill_reachable(state)
    if push_from not in reachable:
        return None
    
    # BFS to find walk path to push_from
    queue = deque([(state, 0)])
    visited = {state.player}
    
    while queue:
        current_state, walk_steps = queue.popleft()
        
        if current_state.player == push_from:
            # Now execute the push
            push_state = step(current_state, direction)
            if push_state is None or push_state.boxes == current_state.boxes:
                return None  # Push failed
            
            return (push_state, walk_steps)
        
        # Try all walk directions
        for walk_dir in ["U", "D", "L", "R"]:
            next_state = step(current_state, walk_dir)
            
            # Only walks (boxes unchanged)
            if next_state is None or next_state.boxes != current_state.boxes:
                continue
            
            if next_state.player in visited:
                continue
            
            visited.add(next_state.player)
            queue.append((next_state, walk_steps + 1))
    
    return None  # Cannot reach push position
