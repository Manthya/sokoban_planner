from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import os

import requests
import json

from sokoban.state import SokobanState
from sokoban.simulator import legal_actions, step


@dataclass
class OllamaPolicy:
    """
    One-step LLM policy using Ollama with structured JSON output.
    """
    model_name: str = "qwen2.5:3b"
    temperature: float = 0.0
    use_cache: bool = True

    # Inference / performance knobs
    num_gpu: int = -1          # -1 = all layers (when GPU enabled)
    num_thread: int = 8
    num_predict: int = 50      # Balanced for speed and quality

    def __post_init__(self):
        self._memo: Dict[int, Tuple[str, float]] = {}
        self._rank_cache: Dict[int, dict] = {}  # Cache for rank_moves results
        self._request_count = 0
        self._cache_hits = 0
        
        # Get Ollama host from environment (for Docker) or use default
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self._check_gpu()

    def _check_gpu(self):
        import subprocess
        try:
            result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=2)
            self._use_gpu = (result.returncode == 0)
            if self._use_gpu:
                print(f"✓ GPU detected! Using num_gpu={self.num_gpu}")
            else:
                print("⚠ GPU not detected by nvidia-smi, using CPU")
        except Exception:
            self._use_gpu = False
            print("⚠ nvidia-smi not found, assuming CPU-only")

    def get_stats(self) -> dict:
        total_calls = self._request_count + self._cache_hits
        hit_rate = self._cache_hits / max(total_calls, 1)
        return {
            "total_requests": self._request_count,
            "cache_hits": self._cache_hits,
            "cache_hit_rate": hit_rate,
            "cache_size": len(self._memo),
            "gpu_enabled": self._use_gpu,
        }

    def _get_coordinates(self, state: SokobanState):
        boxes = []
        targets = []
        player = None
        for r in range(state.rows):
            for c in range(state.cols):
                pos = (r, c)
                if pos in state.boxes:
                    boxes.append(f"({r},{c})")
                if pos in state.targets:
                    targets.append(f"({r},{c})")
                if pos == state.player:
                    player = f"({r},{c})"
        return player, boxes, targets

    def _build_prompt(self, state: SokobanState, restricted_legal: Optional[list] = None) -> str:
        player, boxes, targets = self._get_coordinates(state)
        legal = restricted_legal if restricted_legal is not None else legal_actions(state)
        legal_str = ", ".join(legal) if legal else "NONE"

        push_actions = []
        for a in legal:
            ns = step(state, a)
            if ns and ns.boxes != state.boxes:
                push_actions.append(a)
        push_str = ", ".join(push_actions) if push_actions else "None"
        
        boxes_on_targets = len(state.boxes & state.targets)
        total_boxes = len(state.boxes)

        return f"""You are a Sokoban expert analyzing a puzzle state.

Current State:
- Player: {player}
- Boxes: {', '.join(boxes)}
- Targets: {', '.join(targets)}
- Progress: {boxes_on_targets}/{total_boxes} boxes on targets

Available Moves:
- Legal Moves: {legal_str}
- Push Moves: {push_str}

Task: Analyze this state and recommend the best next move.

1. Assess the current state quality (0.0-1.0):
   - 0.0 = Poor position (boxes blocked, far from goals)
   - 0.5 = Neutral position (some progress possible)
   - 1.0 = Excellent position (boxes near goals, good positioning)

2. Recommend ONE action from Legal Moves that makes the most progress.

3. Rate your confidence in this action (0.0-1.0):
   - 0.0 = Very uncertain, many alternatives
   - 0.5 = Moderately confident
   - 1.0 = Highly confident, clearly best move

Output valid JSON only:
{{
  "state_quality": <float 0.0-1.0>,
  "action": "<U/D/L/R>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<brief explanation>"
}}

Response:
"""

    def predict(self, state: SokobanState, restricted_legal: Optional[list] = None) -> Tuple[str, float]:
        if self.use_cache:
            h = hash(state)
            if h in self._memo:
                self._cache_hits += 1
                return self._memo[h]

        legal = restricted_legal if restricted_legal is not None else legal_actions(state)
        if not legal:
            return ("U", 0.0)

        prompt = self._build_prompt(state, restricted_legal=legal)

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",  # structured output / JSON mode
            "keep_alive": -1,
            "options": {
                "temperature": self.temperature,
                "num_predict": int(self.num_predict),  # <-- uses field now
                "num_gpu": self.num_gpu if self._use_gpu else 0,
                "num_thread": self.num_thread,
            },
        }

        self._request_count += 1
        try:
            resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=60)
            if resp.status_code != 200:
                result = (legal[0], 0.5)
            else:
                response_text = resp.json().get("response", "")
                try:
                    obj = json.loads(response_text)
                    action = str(obj.get("action", "")).upper().strip()

                    # Normalize action
                    if action in ("UP", "U"):
                        action = "U"
                    elif action in ("DOWN", "D"):
                        action = "D"
                    elif action in ("LEFT", "L"):
                        action = "L"
                    elif action in ("RIGHT", "R"):
                        action = "R"

                    # Extract confidence from LLM (default 0.5 if not provided)
                    confidence = float(obj.get("confidence", 0.5))
                    confidence = max(0.0, min(1.0, confidence))  # Clamp to [0, 1]
                    
                    # Extract state quality if provided (for debugging/future use)
                    state_quality = float(obj.get("state_quality", 0.5))
                    
                    if action in legal:
                        result = (action, confidence)
                    else:
                        # Invalid action, but still use confidence to indicate uncertainty
                        result = (legal[0], max(0.1, confidence * 0.3))
                except (json.JSONDecodeError, ValueError, TypeError):
                    result = (legal[0], 0.2)

        except Exception:
            result = (legal[0], 0.5)

        if self.use_cache:
            self._memo[hash(state)] = result
        return result
    
    def query_should_explore(self, current_path: List[str], legal_actions_list: List[str]) -> Tuple[bool, float]:
        """
        Ask LLM: Should I explore a new path or continue with current one?
        
        Returns: (should_explore, confidence_in_decision)
        """
        path_str = " → ".join(current_path) if current_path else "START"
        actions_str = ", ".join(legal_actions_list)
        
        prompt = f"""You are strategically exploring a Sokoban puzzle.

Current Path: {path_str}
Available next actions: {actions_str}

You must decide:
A) CONTINUE with the current path (keep following it)
B) EXPLORE a new path (backtrack and try something different)

Consider:
- Is the current path making good progress?
- Are you stuck or going in circles?
- Would trying a different approach be better?

Output valid JSON only:
{{
  "decision": "<CONTINUE or EXPLORE>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<brief explanation>"
}}

Response:
"""
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": -1,
            "options": {
                "temperature": self.temperature,
                "num_predict": int(self.num_predict),
                "num_gpu": self.num_gpu if self._use_gpu else 0,
                "num_thread": self.num_thread,
            },
        }
        
        self._request_count += 1
        try:
            resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=60)
            if resp.status_code == 200:
                response_text = resp.json().get("response", "")
                try:
                    obj = json.loads(response_text)
                    decision = str(obj.get("decision", "CONTINUE")).upper().strip()
                    confidence = float(obj.get("confidence", 0.5))
                    confidence = max(0.0, min(1.0, confidence))
                    
                    should_explore = decision == "EXPLORE"
                    return (should_explore, confidence)
                except (json.JSONDecodeError, ValueError, TypeError):
                    return (False, 0.3)  # Default to continue on error
        except Exception:
            pass
        
        return (False, 0.5)  # Default to continue
    
    def query_state_value(self, state: SokobanState) -> Tuple[float, str]:
        """
        Ask LLM: How valuable is this state? (for selecting which path to explore)
        
        Returns: (value_0_to_1, reasoning)
        """
        player, boxes, targets = self._get_coordinates(state)
        boxes_on_targets = len(state.boxes & state.targets)
        total_boxes = len(state.boxes)
        
        prompt = f"""You are evaluating a Sokoban puzzle state.

State:
- Player: {player}
- Boxes: {', '.join(boxes)}
- Targets: {', '.join(targets)}
- Progress: {boxes_on_targets}/{total_boxes} boxes on targets

Rate how PROMISING this state is for finding a solution:
- 0.0 = Dead end, very bad position
- 0.3 = Poor, boxes are poorly positioned
- 0.5 = Neutral, some potential
- 0.7 = Good, boxes moving toward goals
- 1.0 = Excellent, nearly solved or very promising

Output valid JSON only:
{{
  "value": <float 0.0-1.0>,
  "reasoning": "<brief explanation>"
}}

Response:
"""
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": -1,
            "options": {
                "temperature": self.temperature,
                "num_predict": int(self.num_predict),
                "num_gpu": self.num_gpu if self._use_gpu else 0,
                "num_thread": self.num_thread,
            },
        }
        
        self._request_count += 1
        try:
            resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=60)
            if resp.status_code == 200:
                response_text = resp.json().get("response", "")
                try:
                    obj = json.loads(response_text)
                    value = float(obj.get("value", 0.5))
                    value = max(0.0, min(1.0, value))
                    reasoning = str(obj.get("reasoning", ""))
                    return (value, reasoning)
                except (json.JSONDecodeError, ValueError, TypeError):
                    return (0.5, "Parse error")
        except Exception:
            pass
        
        return (0.5, "Request error")
    
    def rank_moves(self, state: SokobanState, push_actions: list) -> dict:
        """
        Rank ALL push actions in ONE LLM call (batch ranking).
        This is 10-50x faster than calling predict() for each action.
        Cached for additional speedup on repeated states.
        
        Args:
            state: Current state
            push_actions: List of (direction, box_pos, walk_cost) tuples
        
        Returns:
            dict mapping (direction, box_pos) -> confidence score
        """
        if not push_actions:
            return {}
        
        # Check cache first
        if self.use_cache:
            state_hash = hash(state)
            if state_hash in self._rank_cache:
                self._cache_hits += 1
                cached_result = self._rank_cache[state_hash]
                # Return only rankings for requested actions
                return {k: v for k, v in cached_result.items() 
                       if k in [(d, b) for d, b, _ in push_actions]}
        
        # Build description of available pushes
        push_descriptions = []
        for i, (direction, box_pos, walk_cost) in enumerate(push_actions, 1):
            push_descriptions.append(f"{i}. Push box at {box_pos} {direction}")
        
        pushes_str = "\n".join(push_descriptions)
        
        prompt = f"""You are a Sokoban expert. Rank these possible pushes from best to worst.

Current State:
{state.trimmed_ascii()}

Available Pushes:
{pushes_str}

Task: Rate each push's quality (0.0-1.0):
- 1.0 = Excellent move (pushes toward goal, opens space)
- 0.5 = Neutral move (unclear benefit)
- 0.0 = Bad move (blocks path, pushes away from goal)

Respond in JSON format with confidence for EACH push:
{{
  "rankings": [
    {{"push_num": 1, "confidence": <0.0-1.0>}},
    {{"push_num": 2, "confidence": <0.0-1.0>}},
    ...
  ]
}}
"""

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",            "keep_alive": -1,            "options": {
                "temperature": 0.0,
                "num_predict": 200,  # Safe limit for ~10 rankings
                "num_gpu": self.num_gpu if self._use_gpu else 0,
                "num_thread": self.num_thread,
            },
        }

        self._request_count += 1
        
        try:
            resp = requests.post(f"{self.ollama_host}/api/generate", json=payload, timeout=60)
            if resp.status_code == 200:
                response_text = resp.json().get("response", "")
                obj = json.loads(response_text)
                rankings = obj.get("rankings", [])
                
                # Map push_num to confidence
                result = {}
                for i, (direction, box_pos, _) in enumerate(push_actions, 1):
                    # Find matching ranking
                    confidence = 0.5  # Default
                    for rank in rankings:
                        if rank.get("push_num") == i:
                            confidence = float(rank.get("confidence", 0.5))
                            confidence = max(0.0, min(1.0, confidence))
                            break
                    result[(direction, box_pos)] = confidence
                
                # Cache the result
                if self.use_cache:
                    self._rank_cache[hash(state)] = result
                
                return result
        except Exception:
            pass
        
        # Fallback: uniform scores
        fallback = {(d, b): 0.5 for d, b, _ in push_actions}
        if self.use_cache:
            self._rank_cache[hash(state)] = fallback
        return fallback
