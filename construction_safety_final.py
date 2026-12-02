# =====================================================
# ADS 0613-214 | Project 21 | Roll: 251035037
# Construction Equipment Safety Dispatch
# STAGE 1: Graph Search (BFS, DFS, DLS, IDDFS, A*)
# STAGE 2: CSP (Backtracking Search)
# STAGE 3: Supervised ML (KNN + Decision Tree)
# STAGE 4: Unsupervised ML (K-Means + Elbow)
# =====================================================

import heapq
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.cluster import KMeans

# True = plot window khulbe, False = shudhu .png save hobe
SHOW_PLOTS = False


def finish_plot():
    """Show the plot window or just close it, depending on SHOW_PLOTS."""
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# ---------- Construction site grid ----------
# S = site gate (start)      G = excavation zone (goal)
# # = blocked (building / pit)   M = mud (slow, cost 3)   . = open ground (cost 1)
GRID = [
    "S...#.....",
    "..M.#.M...",
    "..M...M.#.",
    "###.#.....",
    "....#..##.",
    "..M...M...",
    ".##.###.#.",
    "....M.....",
    ".#.##.##..",
    "...M....G.",
]
ROWS, COLS = len(GRID), len(GRID[0])


def find(symbol):
    """Find (row, col) of a symbol in the grid."""
    for r in range(ROWS):
        for c in range(COLS):
            if GRID[r][c] == symbol:
                return (r, c)


START = find("S")
GOAL = find("G")


def step_cost(cell):
    """Cost of entering a cell: mud = 3, everything else = 1."""
    return 3 if GRID[cell[0]][cell[1]] == "M" else 1


def neighbors(cell):
    """4-direction moves (Up, Down, Left, Right), skipping blocked cells."""
    r, c = cell
    result = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] != "#":
            result.append((nr, nc))
    return result


def build_path(parent, node):
    """Walk parent links backwards to rebuild the path."""
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


def path_cost(path):
    """Total cost of a path (sum of cell costs, excluding start)."""
    return sum(step_cost(cell) for cell in path[1:])


# ---------- 1. BFS ----------
def bfs():
    frontier = deque([START])
    parent = {START: None}
    expanded = 0
    while frontier:
        cur = frontier.popleft()          # FIFO queue
        expanded += 1
        if cur == GOAL:
            return build_path(parent, cur), expanded
        for nb in neighbors(cur):
            if nb not in parent:
                parent[nb] = cur
                frontier.append(nb)
    return None, expanded


# ---------- 2. DFS ----------
def dfs():
    frontier = [START]
    parent = {START: None}
    expanded = 0
    while frontier:
        cur = frontier.pop()              # LIFO stack
        expanded += 1
        if cur == GOAL:
            return build_path(parent, cur), expanded
        for nb in neighbors(cur):
            if nb not in parent:
                parent[nb] = cur
                frontier.append(nb)
    return None, expanded


# ---------- 3. Depth-Limited Search ----------
def dls(limit):
    expanded = [0]
    best_depth = {}                       # shallowest depth each cell was reached

    def recurse(node, depth, path):
        if node in best_depth and best_depth[node] <= depth:
            return None                   # already visited at same/shallower depth
        best_depth[node] = depth
        expanded[0] += 1
        if node == GOAL:
            return path
        if depth == limit:
            return "cutoff"
        cutoff = False
        for nb in neighbors(node):
            result = recurse(nb, depth + 1, path + [nb])
            if result == "cutoff":
                cutoff = True
            elif result is not None:
                return result
        return "cutoff" if cutoff else None

    result = recurse(START, 0, [START])
    return result, expanded[0]


# ---------- 4. Iterative Deepening DFS ----------
def iddfs():
    total_expanded = 0
    for limit in range(ROWS * COLS):
        result, exp = dls(limit)
        total_expanded += exp
        if result != "cutoff":
            return result, total_expanded, limit
    return None, total_expanded, None


# ---------- 5. A* (Manhattan heuristic) ----------
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar():
    heap = [(manhattan(START, GOAL), 0, START)]    # (f, g, node)
    parent = {START: None}
    g_cost = {START: 0}
    expanded = 0
    while heap:
        f, g, cur = heapq.heappop(heap)
        if g > g_cost[cur]:
            continue                      # stale entry
        expanded += 1
        if cur == GOAL:
            return build_path(parent, cur), expanded
        for nb in neighbors(cur):
            new_g = g + step_cost(nb)
            if nb not in g_cost or new_g < g_cost[nb]:
                g_cost[nb] = new_g
                parent[nb] = cur
                heapq.heappush(heap, (new_g + manhattan(nb, GOAL), new_g, nb))
    return None, expanded


# ---------- Plot (Stage 1) ----------
def plot_paths(results):
    code = {".": 0, "S": 0, "G": 0, "#": 1, "M": 2}
    matrix = [[code[ch] for ch in row] for row in GRID]
    cmap = ListedColormap(["#f5f5f5", "#444444", "#c68b59"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for ax, (name, path, cost, exp) in zip(axes, results):
        ax.imshow(matrix, cmap=cmap)
        if path:
            ax.plot([p[1] for p in path], [p[0] for p in path],
                    color="red", linewidth=2.5, marker="o", markersize=4)
        ax.text(START[1], START[0], "S", ha="center", va="center", color="green", fontweight="bold")
        ax.text(GOAL[1], GOAL[0], "G", ha="center", va="center", color="blue", fontweight="bold")
        ax.set_title(f"{name}\nCost={cost}, Expanded={exp}")
        ax.set_xticks(range(COLS))
        ax.set_yticks(range(ROWS))
    axes[-1].axis("off")
    fig.suptitle("Stage 1: Excavator Route Search (Dark=Blocked, Brown=Mud)")
    plt.tight_layout()
    plt.savefig("stage1_search.png", dpi=150)
    finish_plot()


def run_stage1():
    print("START:", START, "| GOAL:", GOAL)

    p_bfs, e_bfs = bfs()
    p_dfs, e_dfs = dfs()
    p_dls, e_dls = dls(20)
    p_idd, e_idd, depth = iddfs()
    p_ast, e_ast = astar()

    results = [
        ("BFS", p_bfs, path_cost(p_bfs), e_bfs),
        ("DFS", p_dfs, path_cost(p_dfs), e_dfs),
        ("DLS (limit=20)", p_dls if p_dls != "cutoff" else None,
         path_cost(p_dls) if p_dls not in (None, "cutoff") else "N/A", e_dls),
        (f"IDDFS (depth={depth})", p_idd, path_cost(p_idd), e_idd),
        ("A*", p_ast, path_cost(p_ast), e_ast),
    ]

    print("\n{:<20}{:<12}{:<12}{:<10}".format("Algorithm", "Path Cost", "Steps", "Expanded"))
    print("-" * 54)
    for name, path, cost, exp in results:
        steps = len(path) - 1 if path else "N/A"
        print("{:<20}{:<12}{:<12}{:<10}".format(name, str(cost), str(steps), exp))

    plot_paths(results)


# =====================================================
# STAGE 2: CSP (Backtracking Search)
# Constraint: cranes need a safety buffer, so no other
# machine may sit in a zone next to a crane.
# =====================================================

ZONE_ROWS, ZONE_COLS = 3, 4
ZONES = list(range(ZONE_ROWS * ZONE_COLS))
SOFT_GROUND = {5, 6}                      # soft soil: cranes are NOT allowed here

MACHINES = ["Crane1", "Crane2", "Excavator", "Bulldozer", "Loader", "Roller"]
CRANES = ["Crane1", "Crane2"]


def zones_adjacent(z1, z2):
    """Two zones are adjacent if they touch up/down/left/right."""
    r1, c1 = divmod(z1, ZONE_COLS)
    r2, c2 = divmod(z2, ZONE_COLS)
    return abs(r1 - r2) + abs(c1 - c2) == 1


def get_domain(machine):
    """Allowed zones for a machine. Cranes cannot use soft ground."""
    if machine in CRANES:
        return [z for z in ZONES if z not in SOFT_GROUND]
    return list(ZONES)


def is_consistent(machine, zone, assignment):
    """Check all constraints for placing `machine` in `zone`."""
    for other, other_zone in assignment.items():
        if other_zone == zone:                          # one machine per zone
            return False
        if machine in CRANES or other in CRANES:        # crane safety buffer
            if zones_adjacent(zone, other_zone):
                return False
    return True


def backtrack(assignment, stats, trace):
    """Recursive backtracking search."""
    if len(assignment) == len(MACHINES):
        return assignment

    machine = MACHINES[len(assignment)]
    for zone in get_domain(machine):
        stats["tries"] += 1
        if is_consistent(machine, zone, assignment):
            assignment[machine] = zone
            if len(trace) < 15:
                trace.append(f"  place {machine} -> Z{zone}")
            result = backtrack(assignment, stats, trace)
            if result is not None:
                return result
            del assignment[machine]                # undo (backtrack)
            stats["backtracks"] += 1
            if len(trace) < 15:
                trace.append(f"  BACKTRACK {machine} from Z{zone}")
    return None


def plot_csp(solution):
    """Draw the zone map with the machine placed in each zone."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(0, ZONE_COLS)
    ax.set_ylim(ZONE_ROWS, 0)
    placed = {z: m for m, z in solution.items()}
    for z in ZONES:
        r, c = divmod(z, ZONE_COLS)
        if z in placed:
            color = "#f4a261" if placed[z] in CRANES else "#8ecae6"
        elif z in SOFT_GROUND:
            color = "#c68b59"
        else:
            color = "#f5f5f5"
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor="black"))
        label = f"Z{z}\n{placed[z]}" if z in placed else f"Z{z}\n(free)"
        if z in SOFT_GROUND and z not in placed:
            label = f"Z{z}\nsoft ground"
        ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=10)
    ax.set_title("Stage 2: CSP Machine Placement (Orange=Crane, Blue=Other, Brown=Soft ground)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("stage2_csp.png", dpi=150)
    finish_plot()


def run_stage2():
    stats = {"tries": 0, "backtracks": 0}
    trace = []
    solution = backtrack({}, stats, trace)

    print("\n===== STAGE 2: CSP BACKTRACKING =====")
    print("Search trace (first steps):")
    for line in trace:
        print(line)
    if solution is None:
        print("No solution found.")
        return
    print("\nSolution:")
    for machine in MACHINES:
        print(f"  {machine:<10} -> Zone Z{solution[machine]}")
    print(f"\nTries: {stats['tries']} | Backtracks: {stats['backtracks']}")
    plot_csp(solution)


# =====================================================
# STAGE 3: Supervised ML (KNN + Decision Tree)
# Predict equipment failure: Risk vs Safe
# =====================================================

def make_equipment_data(n=200, seed=42):
    """Fixed-seed synthetic equipment dataset."""
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0, 5000, n)            # engine hours
    vib = rng.uniform(0, 10, n)                # vibration level
    score = 0.6 * hours / 5000 + 0.4 * vib / 10 + rng.normal(0, 0.08, n)
    label = np.where(score > 0.55, "Risk", "Safe")
    return pd.DataFrame({"engine_hours": hours.round(1),
                         "vibration": vib.round(2),
                         "status": label})


def plot_boundaries(knn, tree, X, y, acc_knn, acc_tree):
    """Decision boundary map for both models."""
    xx, yy = np.meshgrid(np.linspace(0, 5000, 300), np.linspace(0, 10, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, model, name, acc in [(axes[0], knn, "KNN (K=5)", acc_knn),
                                 (axes[1], tree, "Decision Tree (depth=3)", acc_tree)]:
        zz = model.predict(grid).reshape(xx.shape)
        zz_num = (zz == "Risk").astype(int)
        ax.contourf(xx, yy, zz_num, alpha=0.3, cmap="RdYlGn_r")
        ax.scatter(X[y == "Safe"][:, 0], X[y == "Safe"][:, 1], c="green", s=15, label="Safe")
        ax.scatter(X[y == "Risk"][:, 0], X[y == "Risk"][:, 1], c="red", s=15, label="Risk")
        ax.set_xlabel("Engine hours")
        ax.set_ylabel("Vibration")
        ax.set_title(f"{name}\nTest accuracy = {acc:.2%}")
        ax.legend()
    fig.suptitle("Stage 3: Equipment Failure Decision Boundaries")
    plt.tight_layout()
    plt.savefig("stage3_boundary.png", dpi=150)
    finish_plot()


def run_stage3():
    df = make_equipment_data()
    df.to_csv("equipment_data.csv", index=False)

    X = df[["engine_hours", "vibration"]].values
    y = df["status"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
    tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)

    acc_knn = accuracy_score(y_test, knn.predict(X_test))
    acc_tree = accuracy_score(y_test, tree.predict(X_test))

    print("\n===== STAGE 3: SUPERVISED ML =====")
    print("Dataset (first 5 rows):")
    print(df.head().to_string(index=False))
    print(f"\nTotal: {len(df)} | Risk: {(y == 'Risk').sum()} | Safe: {(y == 'Safe').sum()}")
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"\nKNN (K=5) accuracy           : {acc_knn:.2%}")
    print(f"Decision Tree (depth=3) acc. : {acc_tree:.2%}")
    print("\nKNN confusion matrix [Risk, Safe]:")
    print(confusion_matrix(y_test, knn.predict(X_test), labels=["Risk", "Safe"]))
    print("Decision Tree confusion matrix [Risk, Safe]:")
    print(confusion_matrix(y_test, tree.predict(X_test), labels=["Risk", "Safe"]))

    plot_boundaries(knn, tree, X, y, acc_knn, acc_tree)


# =====================================================
# STAGE 4: Unsupervised ML (K-Means + Elbow Method)
# Cluster construction site hazard zones
# =====================================================

def run_stage4():
    rng = np.random.default_rng(42)
    centers = [(70, 2), (85, 4), (100, 8), (78, 7)]       # 4 hidden hazard groups
    X = np.vstack([rng.normal([cx, cy], [3.0, 0.8], size=(40, 2)) for cx, cy in centers])

    hazard_df = pd.DataFrame(X.round(2), columns=["noise_db", "dust_level"])
    hazard_df.to_csv("hazard_zones.csv", index=False)

    # Elbow method: WCSS for K = 1..10
    k_values = list(range(1, 11))
    wcss = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_
            for k in k_values]

    print("\n===== STAGE 4: K-MEANS + ELBOW =====")
    print(f"Points: {len(X)}")
    print("\nK   WCSS")
    for k, w in zip(k_values, wcss):
        print(f"{k:<4}{w:.2f}")

    OPTIMAL_K = 4
    print(f"\nOptimal K (from elbow): {OPTIMAL_K}")

    final = KMeans(n_clusters=OPTIMAL_K, n_init=10, random_state=42).fit(X)
    labels, centroids = final.labels_, final.cluster_centers_

    print("\nCentroids (noise_db, dust_level):")
    for i, c in enumerate(centroids):
        print(f"  Cluster {i}: ({c[0]:.2f}, {c[1]:.2f}) | size = {(labels == i).sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(k_values, wcss, marker="o", color="navy")
    axes[0].axvline(OPTIMAL_K, color="red", linestyle="--", label=f"Optimal K = {OPTIMAL_K}")
    axes[0].set_xlabel("Number of clusters (K)")
    axes[0].set_ylabel("WCSS")
    axes[0].set_title("Elbow Method")
    axes[0].set_xticks(k_values)
    axes[0].legend()

    colors = ["#e63946", "#2a9d8f", "#f4a261", "#457b9d"]
    for i in range(OPTIMAL_K):
        axes[1].scatter(X[labels == i, 0], X[labels == i, 1], s=25,
                        color=colors[i], label=f"Hazard zone {i}")
    axes[1].scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X",
                    s=200, label="Centroids")
    axes[1].set_xlabel("Noise (dB)")
    axes[1].set_ylabel("Dust level")
    axes[1].set_title(f"K-Means Clusters (K={OPTIMAL_K})")
    axes[1].legend()

    fig.suptitle("Stage 4: Site Hazard Zone Clustering")
    plt.tight_layout()
    plt.savefig("stage4_kmeans.png", dpi=150)
    finish_plot()


# ---------- Main ----------
if __name__ == "__main__":
    run_stage1()
    run_stage2()
    run_stage3()
    run_stage4()