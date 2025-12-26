"""
server2.py

FastAPI Backend Server - Push solver + full move reconstruction

1. Solve puzzle using WA* + LLM to get push macros (direction, box, walk_cost)
2. From that push list, reconstruct full walk+push move sequence using BFS + step()
3. Return both pushes and detailed moves for visualization
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Tuple, Dict
import time
import heapq
from collections import deque

from sokoban.state import SokobanState, build_state_from_lines
from sokoban.simulator import corner_deadlock, step
from sokoban.push_actions import get_push_actions, apply_push_action_real, flood_fill_reachable
from policy.ollama_policy import OllamaPolicy


app = FastAPI(title="Sokoban Solver API v2", version="3.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "sokoban-api-v2"}


class SokobanLevel(BaseModel):
    level: str
    max_time: Optional[int] = 2000
    solver_type: Optional[str] = "plateau-llm"  # "plateau-llm" or "llm-wa"


class PushAction(BaseModel):
    direction: str
    box_row: int
    box_col: int
    walk_cost: int


class DetailedMove(BaseModel):
    move_type: str          # "walk" or "push"
    direction: str
    player_before: Tuple[int, int]
    player_after: Tuple[int, int]
    box_before: Optional[Tuple[int, int]] = None
    box_after: Optional[Tuple[int, int]] = None
    state_ascii: str
    description: str


class SolutionResponse(BaseModel):
    solved: bool
    pushes: List[PushAction]
    detailed_moves: List[DetailedMove]
    total_pushes: int
    total_moves: int
    time_seconds: float
    expansions: int
    llm_calls: int
    solver_type: str
    initial_state: str
    error: Optional[str] = None


# =====================================================================
# 1. Push-only solver (same style as server.py push version)
# =====================================================================
# Note: apply_push_action_real() is now imported from sokoban.push_actions
# to maintain consistency with eval scripts

def box_goal_heuristic(state: SokobanState, cache: dict = None) -> float:
    if cache is not None:
        state_hash = hash(state)
        if state_hash in cache:
            return cache[state_hash]

    total = 0.0
    for box in state.boxes:
        m = float("inf")
        for goal in state.targets:
            d = abs(box[0] - goal[0]) + abs(box[1] - goal[1])
            m = min(m, d)
        total += m

    if cache is not None:
        cache[state_hash] = total
    return total


def solve_with_plateau_llm_pushes(
    start: SokobanState,
    max_time: int = 2000,
    solver_type: str = "plateau-llm",
) -> dict:
    """
    WA* + LLM solver that returns ONLY push macros.
    """
    if solver_type not in ["plateau-llm", "llm-wa"]:
        return {
            "solved": False,
            "actions": [],
            "expansions": 0,
            "time": 0.0,
            "llm_calls": 0,
            "error": f'Invalid solver_type: {solver_type}. Must be "plateau-llm" or "llm-wa"',
        }

    t0 = time.time()

    if start.is_goal():
        return {
            "solved": True,
            "actions": [],
            "expansions": 0,
            "time": 0.0,
            "llm_calls": 0,
        }

    num_boxes = len(start.boxes)
    if num_boxes == 0:
        return {
            "solved": False,
            "actions": [],
            "expansions": 0,
            "time": 0.0,
            "llm_calls": 0,
            "error": "No boxes in puzzle",
        }

    # Expansion limits
    if num_boxes <= 2:
        max_expansions = 60000
        weight = 3.0
    elif num_boxes <= 4:
        max_expansions = 150000
        weight = 3.0
    elif num_boxes <= 6:
        max_expansions = 650000
        weight = 3.0
    else:
        max_expansions = 650000
        weight = 3.0

    plateau_threshold = 100 if solver_type == "plateau-llm" else 0

    policy = OllamaPolicy(
        model_name="qwen2.5:3b",
        temperature=0.0,
        num_gpu=-1,
        num_thread=8,
        num_predict=30,
    )

    counter = 0
    g_score = 0
    h_score = box_goal_heuristic(start)
    f_score = g_score + weight * h_score
    progress = len(start.boxes & start.targets) / len(start.boxes)

    open_set = [(f_score, -progress, counter, g_score, start, [])]
    visited = set()
    g_scores = {hash(start): g_score}
    heuristic_cache = {}

    expansions = 0
    llm_calls = 0
    best_f_score = f_score
    last_f_improvement = 0
    llm_dominance = 0.0
    max_llm_calls = 1000
    use_llm_ranking = True

    while open_set and expansions < max_expansions:
        if time.time() - t0 > max_time:
            break

        blended_score, _, _, g, current, action_history = heapq.heappop(open_set)
        state_hash = hash(current)
        if state_hash in visited:
            continue
        visited.add(state_hash)
        expansions += 1

        current_h = box_goal_heuristic(current, heuristic_cache)
        current_f = g + weight * current_h

        if current_f < best_f_score - 0.1:
            best_f_score = current_f
            last_f_improvement = expansions

        plateau_size = expansions - last_f_improvement

        # CORE INNOVATION: Dynamic LLM dominance based on plateau severity
        if expansions > 100:
            llm_dominance = min(0.9, plateau_size / 200.0)

        push_actions = get_push_actions(current)
        if not push_actions:
            continue

        llm_best_direction = None
        should_call_llm = (
            use_llm_ranking
            and len(push_actions) > 1
            and plateau_size > plateau_threshold
            and llm_calls < max_llm_calls
        )

        if should_call_llm:
            try:
                best_action_result = policy.predict(current)
                # Policy returns (direction, score)
                if (
                    isinstance(best_action_result, (list, tuple))
                    and len(best_action_result) >= 2
                    and isinstance(best_action_result[0], str)
                ):
                    llm_best_direction = best_action_result[0]
                    llm_calls += 1
                else:
                    print(
                        f"⚠ LLM prediction ignored, unexpected format: "
                        f"{best_action_result!r}"
                    )
            except Exception as e:
                print(f"⚠ LLM prediction error: {e}")

        for direction, box_pos, walk_cost in push_actions:
            # Use real push macro instead of teleporting apply_push_action
            result = apply_push_action_real(current, direction, box_pos)
            if result is None:
                continue
            
            next_state, real_walk_cost = result
            next_hash = hash(next_state)
            new_g = g + real_walk_cost + 1  # walks + 1 push

            if next_hash in g_scores and g_scores[next_hash] <= new_g:
                continue

            if corner_deadlock(next_state):
                continue

            g_scores[next_hash] = new_g
            new_action_history = action_history + [(direction, box_pos, real_walk_cost)]

            if next_state.is_goal():
                # Reconstruct state sequence by replaying actions
                state_sequence = [start]
                current_replay = start
                for dir, box, wcost in new_action_history:
                    result = apply_push_action_real(current_replay, dir, box)
                    if result:
                        next_replay, _ = result
                        state_sequence.append(next_replay)
                        current_replay = next_replay
                
                return {
                    "solved": True,
                    "actions": new_action_history,
                    "state_sequence": state_sequence,
                    "expansions": expansions,
                    "time": time.time() - t0,
                    "llm_calls": llm_calls,
                }

            new_h = box_goal_heuristic(next_state, heuristic_cache)
            new_f = new_g + weight * new_h

            is_llm_recommended = (
                llm_best_direction is not None and llm_best_direction == direction
            )
            action_confidence = 0.95 if is_llm_recommended else 0.5
            blended_priority = (1 - llm_dominance) * new_f + llm_dominance * (
                -action_confidence * 100
            )

            new_progress = len(next_state.boxes & next_state.targets) / len(
                next_state.boxes
            )
            counter += 1

            heapq.heappush(
                open_set,
                (
                    blended_priority,
                    -new_progress,
                    counter,
                    new_g,
                    next_state,
                    new_action_history,
                ),
            )

    return {
        "solved": False,
        "actions": [],
        "expansions": expansions,
        "time": time.time() - t0,
        "llm_calls": llm_calls,
    }


# =====================================================================
# 2. Move reconstruction from state sequence
# =====================================================================
def reconstruct_moves_from_states(
    state_sequence: List[SokobanState], actions: List[Tuple]
) -> List[Dict]:
    """
    Reconstruct full move sequence from solver's state sequence.
    For each transition, find walks then execute push.
    """
    dir_map = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    
    print("\n" + "=" * 60)
    print("STATE-BASED MOVE RECONSTRUCTION")
    print("=" * 60)
    print(f"State sequence length: {len(state_sequence)}")
    print(f"Push actions: {len(actions)}")
    
    all_moves = []
    
    for i in range(len(actions)):
        current_state = state_sequence[i]
        next_state = state_sequence[i + 1]
        direction, box_pos, walk_cost = actions[i]
        box_pos = tuple(box_pos)
        
        dr, dc = dir_map[direction]
        push_from = (box_pos[0] - dr, box_pos[1] - dc)
        box_after = (box_pos[0] + dr, box_pos[1] + dc)
        
        print(f"\nTransition {i + 1}: {direction} box at {box_pos}")
        print(f"  Player: {current_state.player} -> {next_state.player}")
        
        # Find walk path to push position
        if current_state.player != push_from:
            path_moves = find_walk_path(current_state, push_from, dir_map)
            if not path_moves:
                print(f"  ❌ Cannot find walk path to {push_from}")
                # Try direct reconstruction without walks
                # This shouldn't happen since solver verified it
                return []
            
            # Add walk moves
            temp_state = current_state
            for walk_dir, player_before, player_after, state_ascii in path_moves:
                all_moves.append({
                    "move_type": "walk",
                    "direction": walk_dir,
                    "player_before": player_before,
                    "player_after": player_after,
                    "box_before": None,
                    "box_after": None,
                    "state_ascii": state_ascii,
                    "description": f"Walk {walk_dir}",
                })
                temp_state = step(temp_state, walk_dir)
            
            print(f"  ✓ Walked to {push_from} in {len(path_moves)} moves")
        
        # Add push move
        all_moves.append({
            "move_type": "push",
            "direction": direction,
            "player_before": push_from,
            "player_after": next_state.player,
            "box_before": box_pos,
            "box_after": box_after,
            "state_ascii": next_state.render_ascii(),
            "description": f"PUSH #{i + 1}: {direction}",
        })
        print(f"  ✓ Push executed")
    
    print(f"\n✓ SUCCESS: Reconstructed {len(all_moves)} moves")
    return all_moves


def reconstruct_moves_from_pushes(
    initial_state: SokobanState, actions: List[Tuple]
) -> List[Dict]:
    """
    Greedy reconstruction fallback: for each push, find shortest path to push position,
    execute push, repeat. Use this only when state sequence is not available.
    """
    dir_map = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    
    print("\n" + "=" * 60)
    print("GREEDY MOVE RECONSTRUCTION")
    print("=" * 60)
    print(f"Initial state:\n{initial_state.render_ascii()}")
    print(f"Player at: {initial_state.player}")
    print(f"Boxes at: {initial_state.boxes}")
    print(f"Total push actions: {len(actions)}")
    print("\nPush sequence:")
    for i, (direction, box_pos, walk_cost) in enumerate(actions):
        print(f"  Push #{i+1}: {direction} box at {box_pos} (walk_cost={walk_cost})")
    
    all_moves = []
    current_state = initial_state
    
    for push_idx, (direction, box_pos, walk_cost) in enumerate(actions):
        box_pos = tuple(box_pos)
        dr, dc = dir_map[direction]
        push_from = (box_pos[0] - dr, box_pos[1] - dc)
        
        print(f"\n--- Push #{push_idx + 1}: {direction} box at {box_pos} ---")
        print(f"  Need player at {push_from}, currently at {current_state.player}")
        
        # Step 1: Find path from current player position to push_from
        if current_state.player != push_from:
            path_moves = find_walk_path(current_state, push_from, dir_map)
            if not path_moves:
                print(f"  ❌ Cannot reach push position {push_from}")
                print(f"  Current state:\n{current_state.render_ascii()}")
                
                # Debug: try to understand why
                reachable = flood_fill_reachable(current_state)
                print(f"  Reachable positions from {current_state.player}: {len(reachable)} cells")
                print(f"  Is target {push_from} in reachable? {push_from in reachable}")
                if push_from in current_state.walls:
                    print(f"  ⚠ Target is a WALL!")
                if push_from in current_state.boxes:
                    print(f"  ⚠ Target is occupied by a BOX!")
                
                return []
            
            # Execute walk moves
            for walk_dir, player_before, player_after, state_ascii in path_moves:
                all_moves.append({
                    "move_type": "walk",
                    "direction": walk_dir,
                    "player_before": player_before,
                    "player_after": player_after,
                    "box_before": None,
                    "box_after": None,
                    "state_ascii": state_ascii,
                    "description": f"Walk {walk_dir}",
                })
                # Update current state by applying walk
                current_state = step(current_state, walk_dir)
                if current_state is None:
                    print(f"  ❌ Walk failed unexpectedly")
                    return []
            
            print(f"  ✓ Walked to {push_from} in {len(path_moves)} moves")
        
        # Step 2: Execute the push
        if box_pos not in current_state.boxes:
            print(f"  ❌ Box not at expected position {box_pos}")
            print(f"  Boxes are at: {current_state.boxes}")
            return []
        
        push_state = step(current_state, direction)
        if push_state is None or push_state.boxes == current_state.boxes:
            print(f"  ❌ Push execution failed")
            return []
        
        box_after = (box_pos[0] + dr, box_pos[1] + dc)
        all_moves.append({
            "move_type": "push",
            "direction": direction,
            "player_before": current_state.player,
            "player_after": push_state.player,
            "box_before": box_pos,
            "box_after": box_after,
            "state_ascii": push_state.render_ascii(),
            "description": f"PUSH #{push_idx + 1}: {direction}",
        })
        
        current_state = push_state
        print(f"  ✓ Push executed, player now at {current_state.player}")
    
    print(f"\n✓ SUCCESS: All {len(actions)} pushes executed")
    print(f"Total moves: {len(all_moves)}")
    return all_moves


def find_walk_path(state: SokobanState, target_pos: Tuple[int, int], dir_map: dict) -> List[Tuple]:
    """
    BFS to find shortest walk path from state.player to target_pos.
    Returns list of (direction, player_before, player_after, state_ascii) tuples.
    """
    if state.player == target_pos:
        return []
    
    # Pre-check: is target reachable at all?
    reachable = flood_fill_reachable(state)
    if target_pos not in reachable:
        return []
    
    queue = deque([(state, [])])
    visited = {state.player}
    max_iterations = 10000
    iterations = 0
    
    while queue and iterations < max_iterations:
        iterations += 1
        current_state, path = queue.popleft()
        
        if current_state.player == target_pos:
            return path
        
        for direction, (dr, dc) in dir_map.items():
            next_state = step(current_state, direction)
            
            # Only walk moves (boxes unchanged)
            if next_state is None or next_state.boxes != current_state.boxes:
                continue
            
            if next_state.player in visited:
                continue
            
            visited.add(next_state.player)
            new_path = path + [(direction, current_state.player, next_state.player, next_state.render_ascii())]
            queue.append((next_state, new_path))
    
    return []  # No path found


# =====================================================================
# API endpoints
# =====================================================================
@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Sokoban Solver API v2 (push + moves)",
        "version": "3.1.0",
    }


@app.post("/solve", response_model=SolutionResponse)
async def solve_level(request: SokobanLevel):
    try:
        if request.solver_type not in ["plateau-llm", "llm-wa"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid solver_type: {request.solver_type}. "
                    "Must be 'plateau-llm' or 'llm-wa'"
                ),
            )

        lines = request.level.strip().split("\n")
        initial_state = build_state_from_lines(lines)

        result = solve_with_plateau_llm_pushes(
            initial_state,
            max_time=request.max_time,
            solver_type=request.solver_type,
        )

        if result["solved"]:
            # 1) Push macros
            pushes = [
                PushAction(
                    direction=direction,
                    box_row=int(box_pos[0]),
                    box_col=int(box_pos[1]),
                    walk_cost=int(walk_cost),
                )
                for direction, box_pos, walk_cost in result["actions"]
            ]

            # 2) Full moves from states (preferred) or pushes (fallback)
            if "state_sequence" in result and result["state_sequence"]:
                detailed_moves_raw = reconstruct_moves_from_states(
                    result["state_sequence"], result["actions"]
                )
            else:
                detailed_moves_raw = reconstruct_moves_from_pushes(
                    initial_state, result["actions"]
                )

            detailed_moves = [
                DetailedMove(
                    move_type=m["move_type"],
                    direction=m["direction"],
                    player_before=tuple(m["player_before"]),
                    player_after=tuple(m["player_after"]),
                    box_before=tuple(m["box_before"])
                    if m["box_before"] is not None
                    else None,
                    box_after=tuple(m["box_after"])
                    if m["box_after"] is not None
                    else None,
                    state_ascii=m["state_ascii"],
                    description=m["description"],
                )
                for m in detailed_moves_raw
            ]

            return SolutionResponse(
                solved=True,
                pushes=pushes,
                detailed_moves=detailed_moves,
                total_pushes=len(pushes),
                total_moves=len(detailed_moves),
                time_seconds=round(result["time"], 2),
                expansions=result["expansions"],
                llm_calls=result["llm_calls"],
                solver_type=request.solver_type,
                initial_state=initial_state.render_ascii(),
            )
        else:
            return SolutionResponse(
                solved=False,
                pushes=[],
                detailed_moves=[],
                total_pushes=0,
                total_moves=0,
                time_seconds=round(result["time"], 2),
                expansions=result["expansions"],
                llm_calls=result["llm_calls"],
                solver_type=request.solver_type,
                initial_state=initial_state.render_ascii(),
                error=result.get("error", "No solution found"),
            )
    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
