from __future__ import annotations
from sokoban.state import SokobanState

def render(state: SokobanState, trim: bool = False) -> str:
    return state.trimmed_ascii() if trim else state.render_ascii()


def state_for_llm(state: SokobanState, trim: bool = True) -> str:
    """
    A compact representation specifically for LLM prompts.
    Start simple: ASCII (trimmed) is easiest to debug and compare.
    """
    board = state.trimmed_ascii() if trim else state.render_ascii()
    return board
