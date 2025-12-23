"""
FastAPI Backend Server - Push-only version
Returns only push macros (direction + box position), no walk replay.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Tuple
import time
import heapq

from sokoban.state import SokobanState, build_state_from_lines
from sokoban.simulator import corner_deadlock
from sokoban.push_actions import get_push_actions, apply_push_action
from policy.ollama_policy import OllamaPolicy


app = FastAPI(title="Sokoban Solver API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "sokoban-api"}


class SokobanLevel(BaseModel):
    level: str
    max_time: Optional[int] = 600
    solver_type: Optional[str] = "plateau-llm"  # "plateau-llm" or "llm-wa"


class PushAction(BaseModel):
    direction: str
    box_row: int
    box_col: int
    walk_cost: int


class SolutionResponse(BaseModel):
    solved: bool
    pushes: List[PushAction]
    total_pushes: int
    time_seconds: float
    expansions: int
    llm_calls: int
    solver_type: str
    initial_state: str
    error: Optional[str] = None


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


def solve_with_plateau_llm(
    start: SokobanState,
    max_time: int = 600,
    solver_type: str = "plateau-llm",
) -> dict:
    """
    WA* + LLM solver that returns ONLY push macros.
    solver_type:
      - "plateau-llm": plateau-adaptive mode (LLM when search stalls)
      - "llm-wa": THRESHOLD=0 mode (LLM from the beginning)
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

    # Expansion limits (same as wastar)
    if num_boxes <= 2:
        max_expansions = 60000
        weight = 3.0
    elif num_boxes <= 4:
        max_expansions = 150000
        weight = 3.0
    elif num_boxes <= 6:
        max_expansions = 450000
        weight = 3.0
    else:
        max_expansions = 450000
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

    # (blended_score, -progress, counter, g, state, actions)
    open_set = [(f_score, -progress, counter, g_score, start, [])]
    visited = set()
    g_scores = {hash(start): g_score}
    heuristic_cache = {}

    expansions = 0
    llm_calls = 0
    best_f_score = f_score
    last_f_improvement = 0
    llm_dominance = 0.0
    max_llm_calls = 500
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

        if expansions > 100:
            llm_dominance = min(0.9, plateau_size / 200.0)
        else:
            llm_dominance = 0.0 if plateau_threshold > 0 else 0.9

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
                # API-side policy returns (direction, score)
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
            next_state = apply_push_action(current, direction, box_pos)
            if next_state is None:
                continue

            next_hash = hash(next_state)
            new_g = g + walk_cost + 1

            if next_hash in g_scores and g_scores[next_hash] <= new_g:
                continue

            if corner_deadlock(next_state):
                continue

            g_scores[next_hash] = new_g
            new_action_history = action_history + [(direction, box_pos, walk_cost)]

            if next_state.is_goal():
                return {
                    "solved": True,
                    "actions": new_action_history,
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


@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Sokoban Solver API (PUSH-ONLY)",
        "version": "3.0.0",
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

        result = solve_with_plateau_llm(
            initial_state,
            max_time=request.max_time,
            solver_type=request.solver_type,
        )

        if result["solved"]:
            pushes = [
                PushAction(
                    direction=direction,
                    box_row=int(box_pos[0]),
                    box_col=int(box_pos[1]),
                    walk_cost=int(walk_cost),
                )
                for direction, box_pos, walk_cost in result["actions"]
            ]

            return SolutionResponse(
                solved=True,
                pushes=pushes,
                total_pushes=len(pushes),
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
                total_pushes=0,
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

    uvicorn.run(app, host="0.0.0.0", port=8000)
