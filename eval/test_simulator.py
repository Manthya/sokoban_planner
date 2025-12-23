#!/usr/bin/env python3
"""Test the simulator module."""

from sokoban import build_state_from_lines
from sokoban.simulator import step, legal_actions, corner_deadlock

def test_basic_movement():
    """Test player movement without boxes."""
    print("=== Test: Basic Movement ===")
    lines = [
        "#####",
        "#@  #",
        "#####",
    ]
    state = build_state_from_lines(lines)
    print("Initial:")
    print(state.render_ascii())
    print(f"Player: {state.player}")
    
    # Move right
    new_state = step(state, "R")
    print("\nAfter moving RIGHT:")
    print(new_state.render_ascii())
    print(f"Player: {new_state.player}")
    assert new_state.player == (1, 2), "Player should move right"
    
    # Try to move into wall (should fail)
    fail_state = step(state, "U")
    print("\nTrying to move UP into wall:")
    print(f"Result: {fail_state}")
    assert fail_state is None, "Should not be able to move into wall"
    print("✓ Basic movement test passed!\n")


def test_box_pushing():
    """Test pushing a box."""
    print("=== Test: Box Pushing ===")
    lines = [
        "#####",
        "#@$.#",
        "#####",
    ]
    state = build_state_from_lines(lines)
    print("Initial:")
    print(state.render_ascii())
    print(f"Player: {state.player}, Boxes: {state.boxes}")
    
    # Push box right
    new_state = step(state, "R")
    print("\nAfter pushing box RIGHT:")
    print(new_state.render_ascii())
    print(f"Player: {new_state.player}, Boxes: {new_state.boxes}")
    assert new_state.player == (1, 2), "Player should move to box position"
    assert (1, 3) in new_state.boxes, "Box should be pushed right"
    assert (1, 2) not in new_state.boxes, "Box should no longer be at old position"
    print("✓ Box pushing test passed!\n")


def test_box_cannot_push_into_wall():
    """Test that box cannot be pushed into a wall."""
    print("=== Test: Box Cannot Push Into Wall ===")
    lines = [
        "#####",
        "#@$##",
        "#####",
    ]
    state = build_state_from_lines(lines)
    print("Initial:")
    print(state.render_ascii())
    
    # Try to push box into wall
    result = step(state, "R")
    print("\nTrying to push box into wall:")
    print(f"Result: {result}")
    assert result is None, "Should not be able to push box into wall"
    print("✓ Cannot push into wall test passed!\n")


def test_box_cannot_push_into_box():
    """Test that box cannot be pushed into another box."""
    print("=== Test: Box Cannot Push Into Box ===")
    lines = [
        "######",
        "#@$$##",
        "######",
    ]
    state = build_state_from_lines(lines)
    print("Initial:")
    print(state.render_ascii())
    
    # Try to push box into another box
    result = step(state, "R")
    print("\nTrying to push box into another box:")
    print(f"Result: {result}")
    assert result is None, "Should not be able to push box into another box"
    print("✓ Cannot push into box test passed!\n")


def test_legal_actions():
    """Test legal_actions function."""
    print("=== Test: Legal Actions ===")
    lines = [
        "#####",
        "# @ #",
        "#####",
    ]
    state = build_state_from_lines(lines)
    print("Initial (player has space on left and right):")
    print(state.render_ascii())
    
    actions = legal_actions(state)
    print(f"\nLegal actions: {actions}")
    assert "L" in actions, "Left should be legal"
    assert "R" in actions, "Right should be legal"
    assert "U" not in actions, "Up should not be legal (wall)"
    assert "D" not in actions, "Down should not be legal (wall)"
    print("✓ Legal actions test passed!\n")


def test_corner_deadlock():
    """Test corner deadlock detection."""
    print("=== Test: Corner Deadlock ===")
    
    # Box in corner (deadlock)
    lines1 = [
        "####",
        "#$ #",
        "#@ #",
        "# .#",
        "####",
    ]
    state1 = build_state_from_lines(lines1)
    print("Box in top-left corner (not on target):")
    print(state1.render_ascii())
    is_deadlock = corner_deadlock(state1)
    print(f"Deadlock detected: {is_deadlock}")
    assert is_deadlock, "Should detect corner deadlock"
    
    # Box on target in corner (not a deadlock)
    lines2 = [
        "####",
        "#* #",
        "#@ #",
        "#  #",
        "####",
    ]
    state2 = build_state_from_lines(lines2)
    print("\nBox on target in corner:")
    print(state2.render_ascii())
    is_deadlock = corner_deadlock(state2)
    print(f"Deadlock detected: {is_deadlock}")
    assert not is_deadlock, "Should not detect deadlock when box is on target"
    
    print("✓ Corner deadlock test passed!\n")


def test_goal_state():
    """Test goal state detection."""
    print("=== Test: Goal State ===")
    
    # Not a goal
    lines1 = [
        "#####",
        "#@$.#",
        "#####",
    ]
    state1 = build_state_from_lines(lines1)
    print("Box not on target:")
    print(state1.render_ascii())
    print(f"Is goal: {state1.is_goal()}")
    assert not state1.is_goal(), "Should not be goal state"
    
    # Is a goal
    lines2 = [
        "#####",
        "#@* #",
        "#####",
    ]
    state2 = build_state_from_lines(lines2)
    print("\nBox on target:")
    print(state2.render_ascii())
    print(f"Is goal: {state2.is_goal()}")
    assert state2.is_goal(), "Should be goal state"
    
    print("✓ Goal state test passed!\n")


def test_sequence_of_moves():
    """Test a sequence of moves to solve a simple puzzle."""
    print("=== Test: Sequence of Moves ===")
    lines = [
        "#####",
        "#@$.#",
        "#####",
    ]
    state = build_state_from_lines(lines)
    print("Initial state:")
    print(state.render_ascii())
    print(f"Goal: {state.is_goal()}")
    
    # Push the box right onto the target
    state = step(state, "R")
    print("\nAfter move 'R':")
    print(state.render_ascii())
    print(f"Goal: {state.is_goal()}")
    
    assert state.is_goal(), "Should be solved after one push"
    print("✓ Sequence of moves test passed!\n")


if __name__ == "__main__":
    print("Starting Simulator Tests\n")
    print("=" * 50)
    
    test_basic_movement()
    test_box_pushing()
    test_box_cannot_push_into_wall()
    test_box_cannot_push_into_box()
    test_legal_actions()
    test_corner_deadlock()
    test_goal_state()
    test_sequence_of_moves()
    
    print("=" * 50)
    print("\n✓✓✓ All simulator tests passed! ✓✓✓")
