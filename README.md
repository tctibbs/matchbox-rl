# Matchbox-RL

**A Tangible Reinforcement Learning Engine for Python.**

**Matchbox-RL** is a visualization-first AI library based on **Donald Michie's 1961 MENACE** (Machine Educatable Noughts And Crosses Engine).

It implements tabular Q-Learning using Michie's original physical metaphor: **Matchboxes** represent States, and **Colored Beads** represent Actions. This approach makes the probability distributions of the agent tangible, inspectable, and easy to visualize.

**Ideal for:**

* **Education:** Demonstrating Reinforcement Learning concepts with concrete examples.
* **Visualization:** Debugging agents by inspecting their internal state in the terminal.
* **Discrete Games:** Tic-Tac-Toe, Nim, Hexapawn, Grid Worlds.

---

## Key Features

* **Physical Metaphor:** Operates on `Matchbox`, `Bead`, and `pick()` logic to simulate the probabilistic selection of actions.
* **Inspectable State:** Built-in `render()` method prints color-coded bead histograms to the terminal, visualizing the agent's confidence.
* **Smart Colors:** Supports standard names (`"red"`) and **Hex Codes** (`"#FF00AA"`) for TrueColor terminal visualization.
* **Highly Configurable:** Tweak the learning dynamics (reward values, decay, initial bead counts) via `LearningConfig`.
* **Zero Dependencies:** Pure Python. Runs anywhere.

---

## Installation

```bash
pip install matchbox-rl
```

---

## Quick Start

### 1. Create your Beads

Map physical beads to the actions your game understands. You can use standard color names or Hex codes.

```python
from matchbox import Engine, Bead

# The 'action' can be a string, tuple, object, or function
loadout = [
    Bead(name="Attack", action="ATK", color="red"),
    Bead(name="Defend", action="DEF", color="blue"),
    Bead(name="Magic",  action="MAG", color="#8A2BE2")  # Hex support!
]
```

### 2. Initialize the Engine

```python
# Load the machine with the beads
brain = Engine(beads=loadout)

# The agent encounters a state (e.g., a string ID for "Low Health")
state_id = "enemy_has_low_hp"
```

### 3. Play & Train

```python
# 1. Ask the engine for a move (it picks a bead based on probability)
move = brain.get_move(state_id)
print(f"Agent chose: {move}")
# Output: "Agent chose: ATK"

# ... Your game logic executes the move ...
# ... Let's assume the agent WON ...

# 2. Reinforce the behavior
brain.train(result='win')
```

---

## Visualizing the "Brain"

Matchbox-RL allows you to view the agent's learned policy as a physical collection of beads, rather than a matrix of values.

```python
# Inspect a specific state after training
box = brain.boxes["enemy_has_low_hp"]
print(box.render())
```

**Terminal Output:**

```text
Matchbox ID: enemy_has_low_hp
----------------------------------------
 Attack          | ██████████ (10) 71.4%
 Magic           | ███ (3) 21.4%
 Defend          | █ (1) 7.1%
```

*(Note: In your terminal, these bars will be rendered in Red, Violet, and Blue respectively.)*

---

## Configuration

You can adjust the reinforcement schedule by passing a `LearningConfig` object.

```python
from matchbox import LearningConfig

config = LearningConfig(
    initial_beads=4,      # How many beads of each color to start with
    max_beads=20,         # Maximum beads per action
    win_reward=3,         # Beads added for a WIN
    draw_reward=0,        # Beads added for a DRAW
    lose_punishment=1     # Beads removed for a LOSS
)

brain = Engine(beads=loadout, config=config)
```

---

## The History

In 1961, **Donald Michie**, a British AI researcher, did not have a computer powerful enough to test his theories on reinforcement learning. So, he built one out of **304 matchboxes** and thousands of colored beads.

He called it **MENACE** (Machine Educatable Noughts And Crosses Engine). He physically played Tic-Tac-Toe against it, removing beads when it lost and adding beads when it won. Over time, the pile of matchboxes learned to play a perfect game.

**Matchbox-RL** is a faithful software recreation of that physical mechanism.

---

## Examples

See the `examples/` directory:

- **`simple_walk.py`** - 1D Treasure Walk game demonstrating basic learning
- **`tic_tac_toe.py`** - Two agents learning to play Tic-Tac-Toe

```bash
python examples/simple_walk.py
python examples/tic_tac_toe.py
```

---

## License

MIT
