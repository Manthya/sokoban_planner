from __future__ import annotations
from dataclasses import dataclass
from typing import FrozenSet, Tuple, Iterable, List

Coord = Tuple[int, int]

@dataclass(frozen=True)
class SokobanState:
    """
    Immutable state (hashable) for search.
    Walls/targets are stored in the state for simplicity in a flat repo layout.
    """
    rows: int
    cols: int
    walls: FrozenSet[Coord]
    targets: FrozenSet[Coord]
    player: Coord
    boxes: FrozenSet[Coord]

    def __hash__(self) -> int:
        # For transposition/visited: only dynamic parts matter.
        return hash((self.player, self.boxes))

    def is_goal(self) -> bool:
        # Correct condition: All boxes must be on targets.
        # Targets set can be larger than boxes set in some levels.
        return self.boxes.issubset(self.targets)

    def render_ascii(self) -> str:
        grid = [[" " for _ in range(self.cols)] for _ in range(self.rows)]

        for r, c in self.walls:
            grid[r][c] = "#"
        for r, c in self.targets:
            grid[r][c] = "."
        for r, c in self.boxes:
            grid[r][c] = "*" if (r, c) in self.targets else "$"

        pr, pc = self.player
        grid[pr][pc] = "+" if (pr, pc) in self.targets else "@"

        return "\n".join("".join(row) for row in grid)

    def trimmed_ascii(self) -> str:
        """
        Crop board to the minimal bounding rectangle that contains all
        non-space objects (walls/targets/player/boxes). This keeps LLM context shorter.
        """
        points = list(self.walls | self.targets | self.boxes | {self.player})
        rs = [p[0] for p in points]
        cs = [p[1] for p in points]
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)

        # Build full then slice (simpler and robust)
        full = self.render_ascii().splitlines()
        # Handle cases where lines might be shorter than max width
        cropped = []
        for r in range(r0, r1 + 1):
            if r < len(full):
                line = full[r]
                # Pad line if too short
                if len(line) <= c1:
                    line = line.ljust(c1 + 1)
                cropped.append(line[c0 : c1 + 1])
        return "\n".join(cropped)


def _normalize_lines(lines: List[str]) -> List[str]:
    if not lines:
        return []
    width = max(len(l) for l in lines)
    return [l.rstrip("\n").ljust(width) for l in lines]


def build_state_from_lines(lines: List[str]) -> SokobanState:
    """
    Parses a single Sokoban board from ASCII lines.
    Symbols: # wall, . target, @ player, $ box, * box on target, + player on target
    """
    lines = _normalize_lines(lines)
    rows, cols = len(lines), (len(lines[0]) if lines else 0)

    walls = set()
    targets = set()
    boxes = set()
    player = None

    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch == "#":
                walls.add((r, c))
            elif ch == ".":
                targets.add((r, c))
            elif ch == "@":
                player = (r, c)
            elif ch == "+":
                player = (r, c)
                targets.add((r, c))
            elif ch == "$":
                boxes.add((r, c))
            elif ch == "*":
                boxes.add((r, c))
                targets.add((r, c))
            else:
                pass

    if player is None:
        # Fallback or error; raising error is safer
        raise ValueError("Invalid level: no player '@'/'+' found")

    return SokobanState(
        rows=rows,
        cols=cols,
        walls=frozenset(walls),
        targets=frozenset(targets),
        player=player,
        boxes=frozenset(boxes),
    )
