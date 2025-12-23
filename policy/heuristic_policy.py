#!/usr/bin/env python3
"""Heuristic-based policies for Sokoban (non-LLM)."""

from __future__ import annotations
from typing import Tuple
from sokoban.simulator import legal_actions


class GreedyPolicy:
    """
    Greedy policy that prefers moves that:
    1. Push boxes toward goals
    2. Move player toward nearest box
    """
    
    def predict(self, state) -> Tuple[str, float]:
        """Select action that minimizes distance to goals."""
        acts = legal_actions(state)
        if not acts:
            return ("U", 0.0)
        
        # Calculate heuristic for each action
        best_action = acts[0]
        best_score = float('inf')
        
        from sokoban.simulator import step
        
        for action in acts:
            next_state = step(state, action)
            if next_state is None:
                continue
            
            # Heuristic: sum of distances from boxes to nearest goals
            score = self._box_goal_distance(next_state)
            
            if score < best_score:
                best_score = score
                best_action = action
        
        return (best_action, 1.0 / len(acts))
    
    def _box_goal_distance(self, state) -> float:
        """Sum of Manhattan distances from each box to nearest goal."""
        total = 0.0
        for box in state.boxes:
            min_dist = float('inf')
            for goal in state.targets:
                dist = abs(box[0] - goal[0]) + abs(box[1] - goal[1])
                min_dist = min(min_dist, dist)
            total += min_dist
        return total


class PullPolicy:
    """
    Policy that tries to "pull" - prefer moving away from boxes
    to create pulling opportunities.
    """
    
    def predict(self, state) -> Tuple[str, float]:
        acts = legal_actions(state)
        if not acts:
            return ("U", 0.0)
        
        from sokoban.simulator import step, ACTIONS
        
        # Prefer moves that don't push boxes (pulling setup)
        non_push_moves = []
        for action in acts:
            dr, dc = ACTIONS[action]
            pr, pc = state.player
            next_pos = (pr + dr, pc + dc)
            
            # Check if this would push a box
            if next_pos not in state.boxes:
                non_push_moves.append(action)
        
        if non_push_moves:
            # Among non-push moves, prefer ones toward goals
            best_action = non_push_moves[0]
            best_dist = float('inf')
            
            for action in non_push_moves:
                next_state = step(state, action)
                if next_state is None:
                    continue
                
                # Distance from player to nearest box
                pr, pc = next_state.player
                min_dist = float('inf')
                for box in next_state.boxes:
                    dist = abs(pr - box[0]) + abs(pc - box[1])
                    min_dist = min(min_dist, dist)
                
                if min_dist < best_dist:
                    best_dist = min_dist
                    best_action = action
            
            return (best_action, 0.7)
        else:
            # Must push - use greedy
            greedy = GreedyPolicy()
            return greedy.predict(state)


class MixedPolicy:
    """
    Mix of greedy and random - sometimes explore, sometimes exploit.
    """
    
    def __init__(self, greedy_prob: float = 0.7, seed: int = 42):
        self.greedy_prob = greedy_prob
        self.greedy = GreedyPolicy()
        import random
        self._rng = random.Random(seed)
    
    def predict(self, state) -> Tuple[str, float]:
        if self._rng.random() < self.greedy_prob:
            return self.greedy.predict(state)
        else:
            # Random
            acts = legal_actions(state)
            if not acts:
                return ("U", 0.0)
            action = self._rng.choice(acts)
            return (action, 1.0 / len(acts))
