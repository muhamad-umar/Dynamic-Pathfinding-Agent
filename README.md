# Dynamic Pathfinding Agent

A pathfinding visualiser built with Python and Tkinter. Watch GBFS and A* search a grid live, with g(n), h(n), and f(n) shown on every cell.

---

## Requirements

- Python 3.7+
- Tkinter (comes with Python on Windows and macOS)

On Linux:
```bash
sudo apt install python3-tk
```

## Run

```bash
python pathfinding_agent.py
```

No pip installs needed.

---

## How to Use

1. Adjust **Rows** and **Cols** sliders to set grid size
2. Click **Gen Maze** to generate a random maze, or draw walls manually
3. Pick an **Algorithm** (GBFS or A*) and a **Heuristic** (Manhattan or Euclidean)
4. Click **▶ Start Search**
5. When done, click **↺ Replay Agent** to watch the agent walk the path

**Mouse controls on the grid:**
- Left-click / drag → place wall
- Right-click / drag → remove wall
- Select **Start** or **Goal** edit mode to reposition them

---

## Algorithms

**GBFS** — only uses h(n) to pick the next node. Fast but not always optimal.

**A*** — uses f(n) = g(n) + h(n). Always finds the shortest path.

---

## What the Colours Mean

| Colour | Meaning |
|--------|---------|
| Green | Start (S) |
| Red | Goal (G) |
| Yellow | Frontier (in queue) |
| Blue | Visited (expanded) |
| Teal | Final path |
| Black | Wall |
| Cyan dot | Agent |

---

## Cell Values (A* mode)

Each explored cell shows:
```
h: 9       ← heuristic estimate (pink)
  14        ← f(n) total (amber, bold)
g: 5       ← steps from start (bottom)
```

---

## Dynamic Mode

Turn on **Enable obstacle spawning** before replaying. Random walls will appear as the agent moves. If a wall blocks the remaining path, the agent re-plans automatically from its current position.

---

## Files

```
pathfinding_agent.py   ← the full app
README.md              ← this file
```
