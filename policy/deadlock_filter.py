from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Protocol, Optional, List

from sokoban.state import SokobanState
from sokoban.simulator import legal_actions, step, corner_deadlock


class Policy(Protocol):
    def predict(self, state: SokobanState, restricted_legal: Optional[List[str]] = None) -> Tuple[str, float]:
        ...


@dataclass
class DeadlockFilteredPolicy:
    base_policy: Policy

    def predict(self, state: SokobanState, restricted_legal: Optional[List[str]] = None) -> Tuple[str, float]:
        legal = legal_actions(state)
        if not legal:
            return ("U", 0.0)

        safe_actions = []
        for action in legal:
            next_state = step(state, action)
            if next_state and not corner_deadlock(next_state):
                safe_actions.append(action)

        if not safe_actions:
            safe_actions = legal

        if len(safe_actions) == 1:
            return (safe_actions[0], 1.0)

        action, confidence = self.base_policy.predict(state, restricted_legal=safe_actions)
        if action in safe_actions:
            return (action, confidence)
        return (safe_actions[0], confidence * 0.5)


@dataclass
class SmartDeadlockFilteredPolicy:
    base_policy: Policy
    max_candidates: int = 5
    verbose: bool = False

    def _evaluate_action(self, state: SokobanState, action: str) -> Tuple[str, float]:
        next_state = step(state, action)
        if not next_state:
            return (action, 0.0)

        if corner_deadlock(next_state):
            return (action, 0.0)

        if self._has_freeze_deadlock(next_state):
            return (action, 0.0)

        score = 0.1

        def box_distance(s: SokobanState) -> int:
            total = 0
            for box in s.boxes:
                min_dist = min(abs(box[0] - t[0]) + abs(box[1] - t[1]) for t in s.targets)
                total += min_dist
            return total

        before_dist = box_distance(state)
        after_dist = box_distance(next_state)
        progress = before_dist - after_dist

        if progress > 0:
            score += 0.4
        elif progress < 0:
            score -= 0.2

        if state.boxes != next_state.boxes:
            score += 0.5

        mobility_before = self._count_reachable_positions(state)
        mobility_after = self._count_reachable_positions(next_state)
        mobility_change = mobility_after - mobility_before

        if mobility_change < -5:
            score -= 0.3
        elif mobility_change < -2:
            score -= 0.1

        if state.boxes == next_state.boxes:
            player_to_box_before = min(
                abs(state.player[0] - box[0]) + abs(state.player[1] - box[1]) for box in state.boxes
            ) if state.boxes else 999

            player_to_box_after = min(
                abs(next_state.player[0] - box[0]) + abs(next_state.player[1] - box[1]) for box in next_state.boxes
            ) if next_state.boxes else 999

            if player_to_box_after < player_to_box_before:
                score += 0.2

        if self._clears_path(state, next_state):
            score += 0.3

        score = max(0.1, min(1.0, score))
        return (action, score)

    def _has_freeze_deadlock(self, state: SokobanState) -> bool:
        for box in state.boxes:
            if box in state.targets:
                continue

            bx, by = box
            wall_above = (bx - 1, by) in state.walls if bx > 0 else True
            wall_below = (bx + 1, by) in state.walls if bx < state.rows - 1 else True
            wall_left = (bx, by - 1) in state.walls if by > 0 else True
            wall_right = (bx, by + 1) in state.walls if by < state.cols - 1 else True

            if wall_above or wall_below:
                has_row_target = any(t[0] == bx for t in state.targets)
                if not has_row_target:
                    boxes_in_row = [b for b in state.boxes if b[0] == bx]
                    if len(boxes_in_row) >= 2:
                        return True

            if wall_left or wall_right:
                has_col_target = any(t[1] == by for t in state.targets)
                if not has_col_target:
                    boxes_in_col = [b for b in state.boxes if b[1] == by]
                    if len(boxes_in_col) >= 2:
                        return True

        return False

    def _count_reachable_positions(self, state: SokobanState) -> int:
        visited = set()
        queue = [state.player]
        visited.add(state.player)

        while queue:
            x, y = queue.pop(0)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy
                pos = (nx, ny)
                if pos in visited:
                    continue
                if (
                    0 <= nx < state.rows
                    and 0 <= ny < state.cols
                    and pos not in state.walls
                    and pos not in state.boxes
                ):
                    visited.add(pos)
                    queue.append(pos)

        return len(visited)

    def _clears_path(self, state: SokobanState, next_state: SokobanState) -> bool:
        if state.boxes == next_state.boxes:
            return False

        moved_box = None
        for box in state.boxes:
            if box not in next_state.boxes:
                moved_box = box
                break
        if not moved_box:
            return False

        bx, by = moved_box
        is_horizontal_corridor = ((bx - 1, by) in state.walls and (bx + 1, by) in state.walls) if 0 < bx < state.rows - 1 else False
        is_vertical_corridor = ((bx, by - 1) in state.walls and (bx, by + 1) in state.walls) if 0 < by < state.cols - 1 else False
        return is_horizontal_corridor or is_vertical_corridor

    def predict(self, state: SokobanState, restricted_legal: Optional[List[str]] = None) -> Tuple[str, float]:
        if self.verbose:
            print(" [Filter] Called predict()")

        legal = legal_actions(state)
        if not legal:
            return ("U", 0.0)

        evaluated = [self._evaluate_action(state, a) for a in legal]
        safe = [(a, s) for a, s in evaluated if s > 0.0]
        deadlocks = [a for a, s in evaluated if s == 0.0]

        if self.verbose and deadlocks:
            print(f" [Filter] Blocked deadlocks: {deadlocks}")

        if not safe:
            if self.verbose:
                print(f" [Filter] WARNING: All moves deadlock, using {legal[0]}")
            return (legal[0], 0.1)

        if len(safe) == 1:
            if self.verbose:
                print(f" [Filter] Only one safe: {safe[0][0]}")
            return safe[0]

        safe.sort(key=lambda x: x[1], reverse=True)
        candidates = safe[: self.max_candidates]
        candidate_actions = [a for a, _ in candidates]

        if self.verbose:
            cand_str = ", ".join([f"{a}({s:.2f})" for a, s in candidates])
            print(f" [Filter] Asking LLM from: {cand_str}")

        action, confidence = self.base_policy.predict(state, restricted_legal=candidate_actions)

        if action in candidate_actions:
            if self.verbose:
                print(f" [Filter] LLM→{action}")
            return (action, confidence)

        if self.verbose:
            print(f" [Filter] LLM→{action} (bad), using {candidates[0][0]}")
        return candidates[0]
    
    def query_should_explore(self, current_path: List[str], legal_actions_list: List[str]) -> Tuple[bool, float]:
        """Pass-through to base policy for LFS support."""
        return self.base_policy.query_should_explore(current_path, legal_actions_list)
    
    def query_state_value(self, state: SokobanState) -> Tuple[float, str]:
        """Pass-through to base policy for LFS support."""
        return self.base_policy.query_state_value(state)
    
    def rank_moves(self, state: SokobanState, push_actions: list) -> dict:
        """Pass-through to base policy for batch ranking."""
        return self.base_policy.rank_moves(state, push_actions)
