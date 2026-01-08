"""
Coverage Path Planning Pipeline (CPP)

1. Generate workspace grid + obstacles
2. Decompose free-space into rectangular sub-regions
3. Solve region-ordering TSP via ACO (metric closure)
4. Inside region → Dijkstra jump to best corner
5. Comb-coverage to sweep each region
6. Compute metrics (turns, overlap, etc.)
7. Save results + export testcase
"""

from __future__ import annotations
import time
import csv
import os
from datetime import datetime
import matplotlib

from grid_map.generator import generate_random_workspace, plot_region_graph, plot_partition
from traverse.metrics import compute_overlap, count_turns_detail
from traverse.region_traverse import traverse_regions, edges_to_tour
from tsp.closure.acs import ACS
from tsp.closure.virtual_edge import metric_closure_region_graph
from tsp.graph import Graph
from tsp.multitour.aco_tsp import SolveTSPUsingACO

matplotlib.use("Agg") 



def save_grid_txt(grid, filename):
    with open(filename, "w") as f:
        for row in grid:
            f.write("".join(str(int(v)) for v in row) + "\n")

def append_csv(path, **kw):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        # Build row following strict field order
        row = {col: kw.get(col, "") for col in CSV_FIELDS}
        w.writerow(row)


CSV_FIELDS = [
    "testcase",
    "num_regions",
    "tsp_cost",
    "tsp_time",
    "tsp_path",
    "overlap",
    "turns",
    "turns_90",
    "turns_180",
    "dup_cells",
    "total_free",
]

def run_coverage_pipeline(
    width=25,
    height=25,
    seed=None,
    n_ants=10,
    aco_iters=2000,
    aco_patience=200,
    export_testcase=True,
    export_csv="result.csv",
):
    print("=== CPP Pipeline Start ===")

    # Random workspace
    ws = generate_random_workspace(width, height, seed)
    grid = ws["grid"]
    rects = ws["rects"]
    region_info = ws["region_info"]
    adj_true = ws["adj"]
    num_regions = len(rects)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    testcase_name = f"{num_regions}_{timestamp}"

    # create folder
    case_dir = f"testcase/{testcase_name}"
    if export_testcase:
        os.makedirs(case_dir, exist_ok=True)
        save_grid_txt(grid, f"{case_dir}/grid.txt")

    print(f"Testcase: {testcase_name}")

    # Metric closure for region graph (create fake egdes)
    G_close = metric_closure_region_graph(adj_true)

    # Solve TSP using ACS
    ############ CLOSURE ############
    # acs = ACS(Graph(G_close), n_ants=n_ants)
    ############ MULTITOUR ############
    acs = SolveTSPUsingACO(
        mode="ACS",
        colony_size=n_ants,
        alpha=0.1,
        beta=2,
        rho=0.1,
        pheromone_deposit_weight=1.0,
        initial_pheromone=1.0,
        steps=100,
        regions_info=region_info,
        q0=0.9,
    )
    
    t0 = time.time()
    ############ CLOSURE ############
    # best_edges, best_cost = acs.run(iterations=aco_iters, patience=aco_patience)
    ############ MULTITOUR ############
    best_edges, best_cost = acs.run()
    tsp_time = time.time() - t0
    tour_regions = edges_to_tour(best_edges)

    # Traverse all regions (jumps + comb)
    global_path = traverse_regions(tour_regions, region_info, grid)

    # Metrics
    total_free, dup_count, overlap_ratio = compute_overlap(global_path, grid)
    total_turns, t90, t180 = count_turns_detail(global_path)

    # Visualization (with arrows + highlight)
    tsp_fig_path = f"{case_dir}/tsp_graph.png"
    cov_fig_path = f"{case_dir}/coverage.png"

    plot_region_graph(region_info, adj_true, tsp_cycle=tour_regions, save_path=tsp_fig_path, title=f"TSP Graph – cost={best_cost:.2f}")

    plot_partition(grid, rects, path=global_path, title=f"Coverage (overlap={overlap_ratio*100:.2f}%)", save_path=cov_fig_path)

    # Save CSV
    append_csv(
        export_csv,
        testcase=testcase_name,
        num_regions=num_regions,
        tsp_cost=round(best_cost, 2),
        tsp_time=round(tsp_time, 2),
        tsp_path=list(best_edges),
        overlap=f"{overlap_ratio*100:.2f}%",
        turns=total_turns,
        turns_90=t90,
        turns_180=t180,
        dup_cells=dup_count,
        total_free=total_free,
    )

    return {
        "testcase": testcase_name,
        "tour": tour_regions,
    }

# =====================================================================

if __name__ == "__main__":
    res = run_coverage_pipeline(width=15, height=15)
    print("\n=== DONE ===")
    print("TSP Tour:", res["tour"])