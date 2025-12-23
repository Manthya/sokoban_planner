from sokoban.state import build_state_from_lines
from sokoban.parser import parse_microban_file

def test_manual_level():
    lines = [
        "#####",
        "#@$.#",
        "#####",
    ]
    s = build_state_from_lines(lines)

    print("=== Manual level ===")
    print(s.render_ascii())
    print("rows, cols:", s.rows, s.cols)
    print("player:", s.player)
    print("boxes:", sorted(s.boxes))
    print("targets:", sorted(s.targets))
    print("goal?:", s.is_goal())

def test_microban(path: str):
    levels = parse_microban_file(path)
    print("\n=== Microban ===")
    print("num_levels:", len(levels))
    print("\n--- level 1 (trimmed) ---")
    print(levels[0].trimmed_ascii())

if __name__ == "__main__":
    test_manual_level()

    # Update this path to your Microban.txt
    test_microban("data/Microban.txt")
