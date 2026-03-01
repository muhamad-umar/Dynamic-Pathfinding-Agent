"""
Dynamic Pathfinding Agent — Tkinter Edition
Implements GBFS and A* with Manhattan/Euclidean heuristics
Real-time dynamic obstacle spawning and re-planning
"""

import tkinter as tk
import math
import heapq
import random
import time
import threading

# ──────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────
ROWS       = 20
COLS       = 30
CELL_SIZE  = 28

# ──────────────────────────────────────────
#  COLOURS (Dark Theme)
# ──────────────────────────────────────────
BG_MAIN   = "#0F172A"
BG_PANEL  = "#1E293B"
BG_DARK   = "#0D1424"
TEXT_HI   = "#E2E8F0"
TEXT_LO   = "#64748B"
ACCENT    = "#38BDF8"
ACCENT2   = "#F43F5E"
ACCENT3   = "#FACC15"

COLOR = {
    "empty"    : "#1E293B",
    "wall"     : "#020617",
    "start"    : "#22C55E",
    "goal"     : "#F43F5E",
    "frontier" : "#FACC15",
    "visited"  : "#3B5080",
    "path"     : "#00E5A0",
    "agent"    : "#38BDF8",
}

# ──────────────────────────────────────────
#  HEURISTICS
# ──────────────────────────────────────────
def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def euclidean(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

# ──────────────────────────────────────────
#  GRID MODEL
# ──────────────────────────────────────────
class Grid:
    def __init__(self, rows, cols):
        self.rows  = rows
        self.cols  = cols
        self.walls = set()
        self.start = (0, 0)
        self.goal  = (rows-1, cols-1)

    def in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def neighbours(self, r, c):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if self.in_bounds(nr, nc) and (nr,nc) not in self.walls:
                yield (nr, nc)

    def random_maze(self, density=0.30):
        self.walls.clear()
        for r in range(self.rows):
            for c in range(self.cols):
                if (r,c) not in (self.start, self.goal):
                    if random.random() < density:
                        self.walls.add((r,c))

# ──────────────────────────────────────────
#  SEARCH ALGORITHMS (generator-based)
# ──────────────────────────────────────────
def gbfs(grid, heuristic_fn):
    start, goal = grid.start, grid.goal
    h = lambda n: heuristic_fn(n, goal)
    open_set  = []
    heapq.heappush(open_set, (h(start), start))
    came_from = {start: None}
    visited   = set()

    while open_set:
        _, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        yield {'type':'visit', 'node':current,
               'frontier':{n for _,n in open_set},
               'visited':visited, 'path':None}

        if current == goal:
            path = []
            while current is not None:
                path.append(current); current = came_from[current]
            path.reverse()
            yield {'type':'done','path':path,'visited':visited,'frontier':set()}
            return

        for nb in grid.neighbours(*current):
            if nb not in came_from:
                came_from[nb] = current
                heapq.heappush(open_set, (h(nb), nb))

    yield {'type':'no_path','path':None,'visited':visited,'frontier':set()}


def astar(grid, heuristic_fn):
    start, goal = grid.start, grid.goal
    h = lambda n: heuristic_fn(n, goal)
    open_set  = []
    heapq.heappush(open_set, (h(start), 0, start))
    came_from = {start: None}
    g_score   = {start: 0}
    visited   = set()

    while open_set:
        _, g, current = heapq.heappop(open_set)
        if current in visited:
            continue
        visited.add(current)
        yield {'type':'visit', 'node':current,
               'frontier':{n for _,_,n in open_set},
               'visited':visited, 'path':None}

        if current == goal:
            path = []
            while current is not None:
                path.append(current); current = came_from[current]
            path.reverse()
            yield {'type':'done','path':path,'visited':visited,'frontier':set()}
            return

        for nb in grid.neighbours(*current):
            tg = g_score[current] + 1
            if nb not in g_score or tg < g_score[nb]:
                g_score[nb]   = tg
                came_from[nb] = current
                heapq.heappush(open_set, (tg + h(nb), tg, nb))

    yield {'type':'no_path','path':None,'visited':visited,'frontier':set()}

# ──────────────────────────────────────────
#  MAIN APPLICATION
# ──────────────────────────────────────────
class App:
    def __init__(self, root):
        self.root = root
        root.title("Dynamic Pathfinding Agent")
        root.configure(bg=BG_MAIN)
        root.resizable(True, True)

        # State
        self.rows       = ROWS
        self.cols       = COLS
        self.cell_size  = CELL_SIZE
        self.grid       = Grid(self.rows, self.cols)

        self.algorithm  = tk.StringVar(value="A*")
        self.heuristic  = tk.StringVar(value="Manhattan")
        self.edit_mode  = tk.StringVar(value="Wall")
        self.speed_var  = tk.IntVar(value=30)
        self.rows_var   = tk.IntVar(value=ROWS)
        self.cols_var   = tk.IntVar(value=COLS)
        self.dens_var   = tk.IntVar(value=30)
        self.dynamic_var= tk.BooleanVar(value=False)

        self.visited    = set()
        self.frontier   = set()
        self.path       = []
        self.no_path    = False
        self.running    = False
        self.paused     = False
        self.replaying  = False
        self.agent_pos  = None
        self.agent_step = 0
        self.replan_count   = 0
        self.nodes_visited  = 0
        self.path_cost      = 0
        self.exec_time_ms   = 0.0
        self._start_time    = 0.0
        self._search_gen    = None
        self._stop_flag     = False

        self._build_gui()
        self._draw_grid()

    # ─────────────────────────────────────
    #  GUI LAYOUT
    # ─────────────────────────────────────
    def _build_gui(self):
        # Header
        header = tk.Frame(self.root, bg=BG_MAIN)
        header.pack(fill=tk.X, padx=20, pady=(14,4))
        tk.Label(header, text="DYNAMIC PATHFINDING AGENT",
                 fg=ACCENT, bg=BG_MAIN,
                 font=("Consolas", 16, "bold")).pack(side=tk.LEFT)
        tk.Label(header, text="  GBFS  ·  A*  ·  Real-time Re-planning",
                 fg=TEXT_LO, bg=BG_MAIN,
                 font=("Consolas", 9)).pack(side=tk.LEFT)

        # Main area: canvas + sidebar
        main = tk.Frame(self.root, bg=BG_MAIN)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)

        # Canvas
        canvas_frame = tk.Frame(main, bg=BG_DARK)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(
            canvas_frame,
            width  = self.cols * self.cell_size,
            height = self.rows * self.cell_size,
            bg=BG_MAIN, highlightthickness=0
        )
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>",  self._on_left_click)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<Button-3>",  self._on_right_click)
        self.canvas.bind("<B3-Motion>", self._on_right_drag)

        # Sidebar
        sidebar = tk.Frame(main, bg=BG_PANEL, width=250)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=(8,0))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Legend
        self._build_legend()

    def _section(self, parent, text):
        f = tk.Frame(parent, bg=BG_PANEL)
        f.pack(fill=tk.X, padx=10, pady=(10,2))
        tk.Label(f, text=text, fg=ACCENT, bg=BG_PANEL,
                 font=("Consolas", 8, "bold")).pack(side=tk.LEFT)
        tk.Frame(f, bg=TEXT_LO, height=1).pack(side=tk.LEFT, fill=tk.X,
                                                expand=True, padx=(6,0))

    def _slider_row(self, parent, text, variable, from_, to):
        f = tk.Frame(parent, bg=BG_PANEL)
        f.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(f, text=text, fg=TEXT_HI, bg=BG_PANEL,
                 font=("Consolas", 9), width=10, anchor="w").pack(side=tk.LEFT)
        tk.Label(f, textvariable=variable, fg=ACCENT, bg=BG_PANEL,
                 font=("Consolas", 9), width=4).pack(side=tk.RIGHT)
        tk.Scale(f, from_=from_, to=to, orient=tk.HORIZONTAL,
                 variable=variable, showvalue=False,
                 bg=BG_PANEL, fg=ACCENT, troughcolor=BG_DARK,
                 highlightthickness=0, bd=0, length=100).pack(side=tk.RIGHT)

    def _btn(self, parent, text, cmd, bg=ACCENT, fg=BG_MAIN):
        return tk.Button(parent, text=text, command=cmd,
                         bg=bg, fg=fg, font=("Consolas", 9, "bold"),
                         relief=tk.FLAT, activebackground=BG_DARK,
                         activeforeground=TEXT_HI, cursor="hand2", pady=5)

    def _metric_row(self, parent, label, value):
        f = tk.Frame(parent, bg=BG_DARK)
        f.pack(fill=tk.X, padx=6, pady=1)
        tk.Label(f, text=label+":", fg=TEXT_LO, bg=BG_DARK,
                 font=("Consolas", 8), anchor="w", width=14).pack(side=tk.LEFT)
        lbl = tk.Label(f, text=value, fg=ACCENT, bg=BG_DARK,
                       font=("Consolas", 9, "bold"), anchor="e")
        lbl.pack(side=tk.RIGHT)
        return lbl

    def _build_sidebar(self, parent):
        # Grid config
        self._section(parent, "GRID CONFIG")
        self._slider_row(parent, "Rows",     self.rows_var,  5, 50)
        self._slider_row(parent, "Cols",     self.cols_var,  5, 80)
        self._slider_row(parent, "Density%", self.dens_var,  0, 80)
        self._slider_row(parent, "Speed",    self.speed_var, 1, 120)

        bf = tk.Frame(parent, bg=BG_PANEL)
        bf.pack(fill=tk.X, padx=10, pady=(6,0))
        self._btn(bf,"Generate Maze",self._generate_maze, ACCENT,  BG_MAIN).pack(side=tk.LEFT,expand=True,fill=tk.X,padx=(0,3))
        self._btn(bf,"Clear Grid",   self._clear_grid,   BG_DARK,  TEXT_HI).pack(side=tk.LEFT,expand=True,fill=tk.X)

        # Algorithm
        self._section(parent, "ALGORITHM")
        af = tk.Frame(parent, bg=BG_PANEL)
        af.pack(fill=tk.X, padx=10, pady=2)
        for alg in ("GBFS", "A*"):
            tk.Radiobutton(af, text=alg, variable=self.algorithm, value=alg,
                           bg=BG_PANEL, fg=TEXT_HI, selectcolor=BG_DARK,
                           activebackground=BG_PANEL, activeforeground=ACCENT,
                           font=("Consolas", 9)).pack(side=tk.LEFT, padx=8)

        # Heuristic
        self._section(parent, "HEURISTIC")
        hf = tk.Frame(parent, bg=BG_PANEL)
        hf.pack(fill=tk.X, padx=10, pady=2)
        for h in ("Manhattan", "Euclidean"):
            tk.Radiobutton(hf, text=h, variable=self.heuristic, value=h,
                           bg=BG_PANEL, fg=TEXT_HI, selectcolor=BG_DARK,
                           activebackground=BG_PANEL, activeforeground=ACCENT,
                           font=("Consolas", 9)).pack(side=tk.LEFT, padx=6)

        # Edit mode
        self._section(parent, "EDIT MODE")
        ef = tk.Frame(parent, bg=BG_PANEL)
        ef.pack(fill=tk.X, padx=10, pady=2)
        for m in ("Wall", "Start", "Goal"):
            tk.Radiobutton(ef, text=m, variable=self.edit_mode, value=m,
                           bg=BG_PANEL, fg=TEXT_HI, selectcolor=BG_DARK,
                           activebackground=BG_PANEL, activeforeground=ACCENT,
                           font=("Consolas", 9)).pack(side=tk.LEFT, padx=4)

        # Control
        self._section(parent, "CONTROL")
        for text, cmd, bg, fg in [
            ("▶  Start Search",   self._start_search_cmd, ACCENT,  BG_MAIN),
            ("⏸  Pause / Resume", self._toggle_pause,     BG_DARK, TEXT_HI),
            ("⏹  Stop & Reset",   self._stop_reset,       ACCENT2, TEXT_HI),
            ("↺  Replay Agent",   self._replay_agent,     ACCENT3, BG_MAIN),
        ]:
            self._btn(parent, text, cmd, bg, fg).pack(fill=tk.X, padx=10, pady=2)

        # Dynamic
        self._section(parent, "DYNAMIC MODE")
        dk = tk.Frame(parent, bg=BG_PANEL)
        dk.pack(fill=tk.X, padx=10, pady=4)
        tk.Checkbutton(dk, text="Enable obstacle spawning",
                       variable=self.dynamic_var,
                       bg=BG_PANEL, fg=TEXT_HI, selectcolor=BG_DARK,
                       activebackground=BG_PANEL, activeforeground=ACCENT,
                       font=("Consolas", 9)).pack(anchor="w")

        # Metrics
        self._section(parent, "METRICS")
        mf = tk.Frame(parent, bg=BG_DARK)
        mf.pack(fill=tk.X, padx=10, pady=4)
        self.lbl_status    = self._metric_row(mf, "Status",        "IDLE")
        self.lbl_algo      = self._metric_row(mf, "Algorithm",     "—")
        self.lbl_visited   = self._metric_row(mf, "Nodes Visited", "0")
        self.lbl_path_cost = self._metric_row(mf, "Path Cost",     "0")
        self.lbl_time      = self._metric_row(mf, "Time (ms)",     "0.00")
        self.lbl_replans   = self._metric_row(mf, "Re-plans",      "0")

    def _build_legend(self):
        leg = tk.Frame(self.root, bg=BG_MAIN)
        leg.pack(fill=tk.X, padx=20, pady=(2,8))
        for col, txt in [
            (COLOR["start"],    "Start"),
            (COLOR["goal"],     "Goal"),
            (COLOR["frontier"], "Frontier (yellow)"),
            (COLOR["visited"],  "Visited (blue)"),
            (COLOR["path"],     "Path (green)"),
            (COLOR["wall"],     "Wall"),
            (COLOR["agent"],    "Agent"),
        ]:
            f = tk.Frame(leg, bg=BG_MAIN)
            f.pack(side=tk.LEFT, padx=6)
            tk.Label(f, bg=col, width=2, height=1).pack(side=tk.LEFT)
            tk.Label(f, text=txt, bg=BG_MAIN, fg=TEXT_LO,
                     font=("Consolas", 8)).pack(side=tk.LEFT, padx=3)

    # ─────────────────────────────────────
    #  DRAWING
    # ─────────────────────────────────────
    def _draw_grid(self):
        self.canvas.delete("all")
        cs  = self.cell_size
        pad = 1

        for r in range(self.rows):
            for c in range(self.cols):
                x1, y1 = c*cs, r*cs
                x2, y2 = x1+cs, y1+cs
                node   = (r, c)

                if node in self.grid.walls:       fill = COLOR["wall"]
                elif node == self.grid.start:     fill = COLOR["start"]
                elif node == self.grid.goal:      fill = COLOR["goal"]
                elif node in self.path:           fill = COLOR["path"]
                elif node in self.frontier:       fill = COLOR["frontier"]
                elif node in self.visited:        fill = COLOR["visited"]
                else:                             fill = COLOR["empty"]

                self.canvas.create_rectangle(
                    x1+pad, y1+pad, x2-pad, y2-pad,
                    fill=fill, outline="", width=0
                )

                if cs >= 20:
                    if node == self.grid.start:
                        self.canvas.create_text(x1+cs//2, y1+cs//2, text="S",
                            fill="#000", font=("Consolas", max(7, cs//3), "bold"))
                    elif node == self.grid.goal:
                        self.canvas.create_text(x1+cs//2, y1+cs//2, text="G",
                            fill="#fff", font=("Consolas", max(7, cs//3), "bold"))

        # Agent dot
        if self.agent_pos:
            r, c = self.agent_pos
            x1, y1 = c*cs, r*cs
            cx, cy  = x1+cs//2, y1+cs//2
            rad     = max(4, cs//3)
            self.canvas.create_oval(cx-rad, cy-rad, cx+rad, cy+rad,
                                    fill=COLOR["agent"], outline="#fff", width=2)

    # ─────────────────────────────────────
    #  CANVAS INTERACTION
    # ─────────────────────────────────────
    def _cell_from_event(self, event):
        c = event.x // self.cell_size
        r = event.y // self.cell_size
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return (r, c)
        return None

    def _apply_edit(self, cell):
        if cell is None or self.running or self.replaying:
            return
        mode = self.edit_mode.get()
        if mode == "Wall":
            if cell not in (self.grid.start, self.grid.goal):
                self.grid.walls.add(cell)
                self._draw_grid()
        elif mode == "Start":
            if cell not in self.grid.walls and cell != self.grid.goal:
                self.grid.start = cell
                self._draw_grid()
        elif mode == "Goal":
            if cell not in self.grid.walls and cell != self.grid.start:
                self.grid.goal = cell
                self._draw_grid()

    def _remove_wall(self, cell):
        if cell and not self.running and not self.replaying:
            self.grid.walls.discard(cell)
            self._draw_grid()

    def _on_left_click(self, e):      self._apply_edit(self._cell_from_event(e))
    def _on_left_drag(self, e):       self._apply_edit(self._cell_from_event(e))
    def _on_right_click(self, e):     self._remove_wall(self._cell_from_event(e))
    def _on_right_drag(self, e):      self._remove_wall(self._cell_from_event(e))

    # ─────────────────────────────────────
    #  GRID COMMANDS
    # ─────────────────────────────────────
    def _generate_maze(self):
        if self.running: return
        self._stop_reset()
        self.rows = self.rows_var.get()
        self.cols = self.cols_var.get()
        self.grid = Grid(self.rows, self.cols)
        self.grid.random_maze(self.dens_var.get() / 100)
        self.canvas.config(width=self.cols*self.cell_size,
                           height=self.rows*self.cell_size)
        self._draw_grid()

    def _clear_grid(self):
        if self.running: return
        self._stop_reset()
        self.rows = self.rows_var.get()
        self.cols = self.cols_var.get()
        self.grid = Grid(self.rows, self.cols)
        self.canvas.config(width=self.cols*self.cell_size,
                           height=self.rows*self.cell_size)
        self._draw_grid()

    # ─────────────────────────────────────
    #  SEARCH CONTROL
    # ─────────────────────────────────────
    def _hfn(self):
        return manhattan if self.heuristic.get() == "Manhattan" else euclidean

    def _start_search_cmd(self):
        if self.running: return
        self._begin_search(from_node=None)

    def _begin_search(self, from_node=None):
        self.visited  = set()
        self.frontier = set()
        self.path     = []
        self.no_path  = False
        self.nodes_visited  = 0
        self.path_cost      = 0
        self.exec_time_ms   = 0.0
        self.replaying      = False
        self.agent_pos      = None
        self._stop_flag     = False

        src = self.grid
        if from_node:
            src = Grid(self.rows, self.cols)
            src.walls = self.grid.walls.copy()
            src.start = from_node
            src.goal  = self.grid.goal

        fn = gbfs if self.algorithm.get() == "GBFS" else astar
        self._search_gen = fn(src, self._hfn())
        self.running     = True
        self.paused      = False
        self._start_time = time.perf_counter()

        self.lbl_status.config(text="SEARCHING…")
        self.lbl_algo.config(
            text=f"{self.algorithm.get()} [{self.heuristic.get()[:3]}]")

        threading.Thread(target=self._search_loop, daemon=True).start()

    def _search_loop(self):
        while self.running and not self._stop_flag:
            if self.paused:
                time.sleep(0.05)
                continue
            try:
                state = next(self._search_gen)
            except StopIteration:
                self.running = False
                break

            self.visited       = state['visited']
            self.frontier      = state['frontier']
            self.nodes_visited = len(self.visited)

            self.root.after(0, self._draw_grid)
            self.root.after(0, self._refresh_metrics)

            if state['type'] in ('done', 'no_path'):
                elapsed = time.perf_counter() - self._start_time
                self.exec_time_ms = elapsed * 1000
                self.running = False

                if state['type'] == 'done':
                    self.path      = state['path']
                    self.path_cost = len(self.path) - 1
                    self.root.after(0, self._draw_grid)
                    self.root.after(0, self._on_search_done)
                else:
                    self.no_path = True
                    self.root.after(0, lambda: self.lbl_status.config(text="NO PATH FOUND"))
                break

            delay = max(0.005, 1.0 / max(1, self.speed_var.get()))
            time.sleep(delay)

    def _on_search_done(self):
        self.lbl_status.config(text="PATH FOUND ✓")
        self._refresh_metrics()
        if self.dynamic_var.get():
            self.root.after(400, self._replay_agent)

    def _toggle_pause(self):
        if self.running or self.paused:
            self.paused = not self.paused
            self.lbl_status.config(text="PAUSED" if self.paused else "SEARCHING…")

    def _stop_reset(self):
        self._stop_flag     = True
        self.running        = False
        self.paused         = False
        self.replaying      = False
        self.visited        = set()
        self.frontier       = set()
        self.path           = []
        self.no_path        = False
        self.agent_pos      = None
        self.agent_step     = 0
        self.replan_count   = 0
        self.nodes_visited  = 0
        self.path_cost      = 0
        self.exec_time_ms   = 0.0
        self.lbl_status.config(text="IDLE")
        self._refresh_metrics()
        self._draw_grid()

    # ─────────────────────────────────────
    #  AGENT REPLAY
    # ─────────────────────────────────────
    def _replay_agent(self):
        if not self.path or self.running:
            return
        self.replaying  = True
        self.agent_step = 0
        self.agent_pos  = self.path[0]
        self.replan_count = 0
        self.lbl_status.config(text="REPLAYING…")
        self._tick_replay()

    def _tick_replay(self):
        if not self.replaying:
            return
        if self.running:
            self.root.after(100, self._tick_replay)
            return

        if self.dynamic_var.get():
            self._maybe_spawn_obstacle()

        if not self.replaying:  # re-plan triggered
            return

        self.agent_step += 1
        if self.agent_step >= len(self.path):
            self.agent_pos = self.grid.goal
            self.replaying = False
            self._draw_grid()
            self.lbl_status.config(text="ARRIVED ✓")
            return

        self.agent_pos = self.path[self.agent_step]
        self._draw_grid()

        ms = max(40, 1000 // max(1, self.speed_var.get()))
        self.root.after(ms, self._tick_replay)

    def _maybe_spawn_obstacle(self):
        if random.random() > 0.04:
            return
        for _ in range(30):
            r = random.randint(0, self.rows-1)
            c = random.randint(0, self.cols-1)
            node = (r, c)
            if node in (self.grid.start, self.grid.goal):  continue
            if node in self.grid.walls:                    continue
            if node == self.agent_pos:                     continue
            self.grid.walls.add(node)
            remaining = set(self.path[self.agent_step:])
            if node in remaining:
                self.replan_count += 1
                self._refresh_metrics()
                self.replaying = False
                self._begin_search(from_node=self.agent_pos)
            return

    # ─────────────────────────────────────
    #  METRICS
    # ─────────────────────────────────────
    def _refresh_metrics(self):
        self.lbl_visited.config(text=str(self.nodes_visited))
        self.lbl_path_cost.config(text=str(self.path_cost))
        self.lbl_time.config(text=f"{self.exec_time_ms:.2f}")
        self.lbl_replans.config(text=str(self.replan_count))


# ──────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()