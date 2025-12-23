from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import time

from sokoban.state import SokobanState
from sokoban.simulator import step, legal_actions, corner_deadlock


@dataclass
class BeamResult:
    solved: bool
    solution: List[str]
    expansions: int
    llm_calls: int
    time_sec: float
    final_state: SokobanState


def beam_search(
    start: SokobanState,
    policy,
    beam_width: int = 64,
    max_depth: int = 200,
    prune_deadlocks: bool = True,
) -> BeamResult:
    """
    Beam search guided by a one-step policy:
    - Expand each node by trying policy's suggested move first, then other legal moves.
    - Keep top beam_width nodes at each depth (FIFO/heuristic-lite baseline).
    """
    t0 = time.time()

    if start.is_goal():
        return BeamResult(True, [], 0, 0, 0.0, start)

    # Each entry: (state, path)
    beam: List[Tuple[SokobanState, List[str]]] = [(start, [])]
    visited_depth: Dict[int, int] = {hash(start): 0}

    expansions = 0
    llm_calls = 0

    for depth in range(max_depth):
        candidates: List[Tuple[SokobanState, List[str]]] = []

        for state, path in beam:
            # Goal check
            if state.is_goal():
                return BeamResult(True, path, expansions, llm_calls, time.time() - t0, state)

            # Ask policy once per expanded node
            a_pred, _conf = policy.predict(state)
            llm_calls += 1

            # Order actions: predicted first, then the rest
            acts = legal_actions(state)
            if a_pred in acts:
                ordered = [a_pred] + [a for a in acts if a != a_pred]
            else:
                ordered = acts

            for a in ordered:
                nxt = step(state, a)
                if nxt is None:
                    continue

                if prune_deadlocks and corner_deadlock(nxt):
                    continue

                expansions += 1
                new_path = path + [a]

                # visited pruning (keep shallowest)
                h = hash(nxt)
                best = visited_depth.get(h)
                if best is not None and best <= len(new_path):
                    continue
                visited_depth[h] = len(new_path)

                if nxt.is_goal():
                    return BeamResult(True, new_path, expansions, llm_calls, time.time() - t0, nxt)

                candidates.append((nxt, new_path))

        if not candidates:
            break

        # Simple beam selection: prefer shorter paths (all same depth) and keep first N.
        # You can later add a heuristic here (e.g., boxes-on-target count).
        beam = candidates[:beam_width]

    # Failed
    return BeamResult(False, [], expansions, llm_calls, time.time() - t0, beam[0][0] if beam else start)
