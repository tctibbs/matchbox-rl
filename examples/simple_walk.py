#!/usr/bin/env python3
"""2D Grid World (Treasure Hunt) example.

The World:
    XXXXXX
    X---TX
    X-X--X
    X-S--X
    XXXXXX

Legend:
    X = Wall (death)
    T = Treasure (win)
    S = Start position
    - = Walkable

Actions: UP, DOWN, LEFT, RIGHT

This example demonstrates how matchbox learning discovers
the optimal path to treasure while avoiding obstacles.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from matchbox import Bead, Engine, LearningConfig

# Grid layout with obstacle
GRID = [
    "XXXXXX",
    "X---TX",
    "X-X--X",
    "X-S--X",
    "XXXXXX",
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

    Uses step-by-step training:
    - Each surviving move gets step_reward (+1)
    - The winning move gets win_reward (+10) bonus
    - Fatal moves get lose_punishment (-3)

    This teaches the agent that shorter paths are better.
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
            engine.clear_history()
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

        # Check if hit wall (death) - punish only the fatal move
        if is_wall(new_pos):
            if training:
                engine.train("lose")
            else:
                engine.clear_history()
            return "lose"

        pos = new_pos
        steps += 1

        # Check if reached treasure - big bonus for winning move!
        if pos == TREASURE:
            if training:
                engine.train("win")  # Big reward for the winning move
            else:
                engine.clear_history()
            return "win"

        # Survived this step - small reward, then continue
        if training:
            engine.train("step")

    # Timeout
    engine.clear_history()
    return "lose"


def render_grid():
    """Render the grid with colors."""
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    GRAY = "\033[90m"

    print("Grid World:")
    for row in GRID:
        line = "  "
        for cell in row:
            if cell == "X":
                line += f"{RED}█{RESET}"
            elif cell == "S":
                line += f"{GREEN}S{RESET}"
            elif cell == "T":
                line += f"{YELLOW}★{RESET}"
            else:
                line += f"{GRAY}·{RESET}"
        print(line)
    print()


def main():
    # Create beads for our four actions
    beads = [
        Bead("Up", "UP", "cyan"),
        Bead("Down", "DOWN", "magenta"),
        Bead("Left", "LEFT", "red"),
        Bead("Right", "RIGHT", "green"),
    ]

    # Configure learning parameters
    # Only reward winning move, punish fatal move
    config = LearningConfig(
        initial_beads=3,
        max_beads=50,
        win_reward=5,       # Only winning move gets reward
        lose_punishment=3,  # Punish fatal move
        step_reward=0,      # No reward for just surviving
    )

    engine = Engine(beads=beads, config=config)

    # Print the colored grid
    render_grid()

    # Training phase
    print("Training the agent...")
    wins = 0
    episodes = 5000

    for i in range(episodes):
        result = play_game(engine)
        if result == "win":
            wins += 1

        if (i + 1) % 1000 == 0:
            print(f"  Episode {i + 1}: Win rate = {wins / (i + 1) * 100:.1f}%")

    print(f"\nFinal win rate: {wins / episodes * 100:.1f}%")

    # Show example games
    print("\n" + "=" * 50)
    print("EXAMPLE GAMES (post-training)")
    print("=" * 50)
    for game_num in range(2):
        print(f"\nGame {game_num + 1}:")
        pos = START
        path = [f"  Start {pos}"]
        for _ in range(20):
            state_id = f"{pos[0]},{pos[1]}"
            try:
                action = engine.get_move(state_id)
            except RuntimeError:
                action = random.choice(list(MOVES.keys()))
            engine.clear_history()

            delta = MOVES[action]
            new_pos = (pos[0] + delta[0], pos[1] + delta[1])

            if is_wall(new_pos):
                path.append(f"  → {action} → WALL (lose)")
                break
            pos = new_pos
            if pos == TREASURE:
                path.append(f"  → {action} → {pos} ★ WIN!")
                break
            path.append(f"  → {action} → {pos}")
        print("\n".join(path))

    # Show what the agent learned at key positions
    print("\n" + "=" * 50)
    print("LEARNED POLICIES")
    print("=" * 50)

    key_states = [
        (START, "Start (avoids obstacle above)"),
        ((2, 4), "Below treasure (learned: go UP!)"),
    ]

    for pos, label in key_states:
        state_id = f"{pos[0]},{pos[1]}"
        if state_id in engine.boxes:
            print(f"\n{label}:")
            print(engine.render_box(state_id))


if __name__ == "__main__":
    main()
