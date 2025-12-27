#!/usr/bin/env python3
"""Simple 1D Walking Game (Treasure Walk) example.

The World: A hallway with 5 tiles [0, 1, 2, 3, 4]
Start: Player starts at position 2 (middle)
Goal: Reach position 4 (Treasure) -> Win
Death: Reach position 0 (Pit) -> Lose
Actions: Move LEFT (-1) or RIGHT (+1)

This example demonstrates how matchbox learning discovers
that moving RIGHT is always the optimal strategy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from matchbox import Bead, Engine, LearningConfig


def play_game(engine: Engine, training: bool = True) -> str:
    """Play one episode of the treasure walk game.

    Args:
        engine: The matchbox learning engine.
        training: Whether to update the engine after the game.

    Returns:
        The game result: 'win' or 'lose'.
    """
    position = 2  # Start in the middle

    while position not in (0, 4):
        state_id = str(position)
        action = engine.get_move(state_id)

        if action == "LEFT":
            position -= 1
        elif action == "RIGHT":
            position += 1

    result = "win" if position == 4 else "lose"

    if training:
        engine.train(result)
    else:
        engine.clear_history()

    return result


def main():
    # Create beads for our two actions
    beads = [
        Bead("Left", "LEFT", "red"),
        Bead("Right", "RIGHT", "blue"),
    ]

    # Configure learning parameters
    config = LearningConfig(
        initial_beads=5,
        max_beads=20,
        win_reward=3,
        lose_punishment=1,
    )

    engine = Engine(beads=beads, config=config)

    # Training phase
    print("Training the agent...")
    wins = 0
    episodes = 500

    for i in range(episodes):
        result = play_game(engine)
        if result == "win":
            wins += 1

        if (i + 1) % 100 == 0:
            print(f"  Episode {i + 1}: Win rate = {wins / (i + 1) * 100:.1f}%")

    print(f"\nFinal win rate: {wins / episodes * 100:.1f}%")

    # Show what the agent learned
    print("\n" + "=" * 50)
    print("LEARNED POLICIES")
    print("=" * 50)

    for pos in [1, 2, 3]:
        state_id = str(pos)
        if state_id in engine.boxes:
            print(f"\nPosition {pos}:")
            print(engine.render_box(state_id))

    # The agent should have learned:
    # - Position 3: Always go RIGHT (immediate win)
    # - Position 2: Go RIGHT (gets to position 3, then wins)
    # - Position 1: Go RIGHT (only chance to survive)


if __name__ == "__main__":
    main()
