from __future__ import annotations
from typing import List, Tuple
from sokoban.state import SokobanState, build_state_from_lines


def parse_microban_text(text: str) -> List[SokobanState]:
    """
    Microban format: comment lines often start with ';', and levels are separated by blank lines.
    """
    levels: List[SokobanState] = []
    current: List[str] = []

    for raw in text.splitlines():
        line = raw.rstrip("\n")

        # Skip comment/metadata lines
        if line.startswith(";") or line.startswith("::"):
            continue

        if line.strip() == "":
            if current:
                levels.append(build_state_from_lines(current))
                current = []
            continue

        current.append(line)

    if current:
        levels.append(build_state_from_lines(current))

    return levels


def parse_microban_file(path: str) -> List[SokobanState]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_microban_text(f.read())
