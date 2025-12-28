#!/usr/bin/env python3
"""2D Grid World (Treasure Hunt) example.

The World:
    XXXXXXX
    X---XTX
    X-----X
    X--S--X
    X--X--X
    X-----X
    XXXXXXX

Legend:
    X = Wall/Death (outer edge + internal obstacles)
    T = Treasure (win)
    S = Start position
    - = Walkable

Actions: UP, DOWN, LEFT, RIGHT

This example demonstrates how matchbox learning discovers
the optimal path to treasure while avoiding walls.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from matchbox import Bead, Engine, LearningConfig

# Grid layout
GRID = [
    "XXXXXXX",
    "X---XTX",
    "X-----X",
    "X--S--X",
    "X--X--X",
    "X-----X",
    "XXXXXXX",
]

# Find key positions
START = None
TREASURE = None
for row_idx, row in enumerate(GRID):
    for col_idx, cell in enumerate(row):
        if cell == "S":
            START = (row_idx, col_idx)
        elif cell == "T":
            TREASURE = (row_idx, col_idx)

# Movement directions
MOVES = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}


def is_wall(pos: tuple[int, int]) -> bool:
    """Check if position is a wall or out of bounds."""
    row, col = pos
    if row < 0 or row >= len(GRID) or col < 0 or col >= len(GRID[0]):
        return True
    return GRID[row][col] == "X"


def play_game(engine: Engine, training: bool = True, max_steps: int = 50) -> str:
    """Play one episode of the grid world game.

    Args:
        engine: The matchbox learning engine.
        training: Whether to update the engine after the game.
        max_steps: Maximum steps before timeout (lose).

    Returns:
        The game result: 'win' or 'lose'.
    """
    pos = START
    steps = 0

    while steps < max_steps:
        state_id = f"{pos[0]},{pos[1]}"
        try:
            action = engine.get_move(state_id)
        except RuntimeError:
            # Matchbox empty - pick randomly
            action = random.choice(list(MOVES.keys()))
            engine.clear_history()  # No move to train
            # Still need to simulate the move
            delta = MOVES[action]
            new_pos = (pos[0] + delta[0], pos[1] + delta[1])
            if is_wall(new_pos):
                return "lose"
            pos = new_pos
            steps += 1
            if pos == TREASURE:
                return "win"
            continue

        # Calculate new position
        delta = MOVES[action]
        new_pos = (pos[0] + delta[0], pos[1] + delta[1])

        # Check if hit wall (death) - train immediately
        if is_wall(new_pos):
            if training:
                engine.train("lose")
            else:
                engine.clear_history()
            return "lose"

        pos = new_pos
        steps += 1

        # Check if reached treasure (win) - train immediately
        if pos == TREASURE:
            if training:
                engine.train("win")
            else:
                engine.clear_history()
            return "win"

        # Survived this step - train immediately
        if training:
            engine.train("step")
        else:
            engine.clear_history()

    # Timeout - treat as lose (but no move to punish since we cleared history)
    engine.clear_history()
    return "lose"


def main():
    # Create beads for our four actions
    beads = [
        Bead("Up", "UP", "cyan"),
        Bead("Down", "DOWN", "magenta"),
        Bead("Left", "LEFT", "red"),
        Bead("Right", "RIGHT", "green"),
    ]

    # Configure learning parameters
    # Step-by-step rewards: +1 survive, +2 win, -2 death
    config = LearningConfig(
        initial_beads=10,
        max_beads=30,
        win_reward=2,
        lose_punishment=2,
        step_reward=1,
    )

    engine = Engine(beads=beads, config=config)

    # Print the grid
    print("Grid World:")
    for row in GRID:
        print(f"  {row}")
    print()

    # Training phase
    print("Training the agent...")
    wins = 0
    episodes = 1000

    for i in range(episodes):
        result = play_game(engine)
        if result == "win":
            wins += 1

        if (i + 1) % 200 == 0:
            print(f"  Episode {i + 1}: Win rate = {wins / (i + 1) * 100:.1f}%")

    print(f"\nFinal win rate: {wins / episodes * 100:.1f}%")

    # Show what the agent learned at key positions
    print("\n" + "=" * 50)
    print("LEARNED POLICIES")
    print("=" * 50)

    key_states = [
        (START, "Start (3,3)"),
        ((1, 3), "Near wall (1,3)"),
        ((1, 4), "Near treasure (1,4)"),
    ]

    for pos, label in key_states:
        state_id = f"{pos[0]},{pos[1]}"
        if state_id in engine.boxes:
            print(f"\n{label}:")
            print(engine.render_box(state_id))


if __name__ == "__main__":
    main()
