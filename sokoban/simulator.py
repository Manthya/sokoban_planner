from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from sokoban.state import SokobanState, Coord


ACTIONS: Dict[str, Tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

ACTION_WORD_TO_UDLR: Dict[str, str] = {
    "UP": "U",
    "DOWN": "D",
    "LEFT": "L",
    "RIGHT": "R",
}


def _normalize_action(action: str) -> str:
    a = action.strip().upper()
    if a in ACTIONS:
        return a
    return ACTION_WORD_TO_UDLR.get(a, a)


def legal_actions(state: SokobanState) -> List[str]:
    out = []
    for a in ["U", "D", "L", "R"]:
        if step(state, a) is not None:
            out.append(a)
    return out


def step(state: SokobanState, action: str) -> Optional[SokobanState]:
    """
    Apply one action (one-step transition function).

    Rules implemented:
    - Player moves one square orthogonally (U/D/L/R).
    - Walls and boxes block movement.
    - If moving into a box, player pushes it ONE square if the square beyond is empty.
    - Pushing into a wall/box is illegal.
    - Pulling is not possible.
    """
    action = _normalize_action(action)
    if action not in ACTIONS:
        return None

    dr, dc = ACTIONS[action]
    pr, pc = state.player
    nxt = (pr + dr, pc + dc)

    # Optional bounds safety
    if not (0 <= nxt[0] < state.rows and 0 <= nxt[1] < state.cols):
        return None

    # wall blocks
    if nxt in state.walls:
        return None

    # pushing?
    if nxt in state.boxes:
        beyond = (nxt[0] + dr, nxt[1] + dc)

        # bounds safety
        if not (0 <= beyond[0] < state.rows and 0 <= beyond[1] < state.cols):
            return None

        # can't push into wall/box
        if beyond in state.walls or beyond in state.boxes:
            return None

        new_boxes = set(state.boxes)
        new_boxes.remove(nxt)
        new_boxes.add(beyond)

        return SokobanState(
            rows=state.rows,
            cols=state.cols,
            walls=state.walls,
            targets=state.targets,
            player=nxt,
            boxes=frozenset(new_boxes),
        )

    # normal move
    return SokobanState(
        rows=state.rows,
        cols=state.cols,
        walls=state.walls,
        targets=state.targets,
        player=nxt,
        boxes=state.boxes,
    )


def corner_deadlock(state: SokobanState) -> bool:
    """
    Simple deadlock: any box stuck in a non-target corner (two perpendicular walls).
    Cheap pruning commonly used in Sokoban solvers. [web:121]
    """
    walls = state.walls
    targets = state.targets

    for (r, c) in state.boxes:
        if (r, c) in targets:
            continue

        up = (r - 1, c) in walls
        dn = (r + 1, c) in walls
        lf = (r, c - 1) in walls
        rt = (r, c + 1) in walls

        if (up and lf) or (up and rt) or (dn and lf) or (dn and rt):
            return True

    return False
