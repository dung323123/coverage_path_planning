"""
Coverage Path Planning Pipeline (CPP) - Extended

Modified version: 
Run 2 TSP methods:
    A) Metric-closure + ACS (closure)
    B) MultiTour ACO (multitour)
Export:
    - result_closure.csv
    - result_multitour.csv
"""

from __future__ import annotations
import time
import csv
import os
from datetime import datetime
import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from typing import List, Dict
import traceback

matplotlib.use("Agg")

# Import project components
from grid_map.generator import decomposition
from grid_map.generator import plot_region_graph, plot_partition
from grid_map.generator import Cell
from traverse.metrics import compute_overlap, count_turns_detail
from traverse.region_traverse import traverse_regions, edges_to_tour

from tsp.closure.acs import ACS
from tsp.closure.virtual_edge import metric_closure_region_graph
from tsp.graph import Graph
from tsp.multitour.aco_tsp import SolveTSPUsingACO
from boustrophedon_cellular_decomposition.graph import makeGraph, GraphType
from boustrophedon_cellular_decomposition.bcd import Boustrophedon_traverse_region


# --------------------------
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

GLOBAL_CSV_CLOSURE = "result_closure.csv"
GLOBAL_CSV_MULTITOUR = "result_multitour.csv"
GLOBAL_CSV_COMPLETE ="result_complete.csv"


# --------------------------
def save_grid_txt(grid, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        for row in grid:
            f.write("".join(str(int(v)) for v in row) + "\n")


def append_csv(path, **kw):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        row = {col: kw.get(col, "") for col in CSV_FIELDS}
        w.writerow(row)


# --------------------------
def run_coverage_pipeline(
    grid_path: str,
    n_ants=10,
    output_dir=None
):
    grid: np.array
    cells: List[Cell]
    grid, cells = decomposition(grid_path)
    
    regions_info: Dict[int, Cell]={}
    for index, cell in enumerate(cells):
        if cell is None: continue
        regions_info[index]=cell
    testcase_name = os.path.basename(output_dir)
    case_dir = output_dir 
    adj_true=makeGraph(regions_info, GraphType.ADJACENCY)
   
        
    print("=== CPP Pipeline Start ===")
    
    # -------------------------------------------------------------
    # ======================  A) MULTITOUR  ========================
    # -------------------------------------------------------------
    print("Running MULTITOUR...")

    acs_mt = SolveTSPUsingACO(
        mode="ACS",
        colony_size=n_ants,
        alpha=0.1,
        beta=2,
        rho=0.1,
        pheromone_deposit_weight=1.0,
        initial_pheromone=1.0,
        steps=100,
        regions_info=regions_info,
        q0=0.9,
    )

    t0 = time.time()
    best_edges_mt, best_cost_mt = acs_mt.run()
    tsp_time_mt = time.time() - t0

    tour_regions_mt = edges_to_tour(best_edges_mt)
    # print(f"best tour: ", tour_regions_mt)
    global_path_mt = Boustrophedon_traverse_region(tour_regions_mt, regions_info, grid)

    total_free_mt, dup_count_mt, overlap_ratio_mt = compute_overlap(global_path_mt, grid)
    total_turns_mt, t90_mt, t180_mt = count_turns_detail(global_path_mt)

    # save figures
    plot_region_graph(
        regions_info, adj_true, tsp_cycle=tour_regions_mt,
        save_path=f"{case_dir}/tsp_graph_multitour.png",
        title=f"TSP Graph MULTITOUR – cost={best_cost_mt:.2f}",
    )
    plot_partition(
        grid, regions_info, path=global_path_mt,
        title=f"Coverage MULTITOUR (overlap={overlap_ratio_mt*100:.2f}%)",
        save_path=f"{case_dir}/coverage_multitour.png",
    )

    # Write CSV (global & local)
    append_csv(
        GLOBAL_CSV_MULTITOUR,
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_mt, 2),
        tsp_time=round(tsp_time_mt, 2),
        tsp_path=list(best_edges_mt),
        overlap=f"{overlap_ratio_mt*100:.2f}%",
        turns=total_turns_mt,
        turns_90=t90_mt,
        turns_180=t180_mt,
        dup_cells=dup_count_mt,
        total_free=total_free_mt,
    )

    append_csv(
        os.path.join(case_dir, "result_multitour.csv"),
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_mt, 2),
        tsp_time=round(tsp_time_mt, 2),
        tsp_path=list(best_edges_mt),
        overlap=f"{overlap_ratio_mt*100:.2f}%",
        turns=total_turns_mt,
        turns_90=t90_mt,
        turns_180=t180_mt,
        dup_cells=dup_count_mt,
        total_free=total_free_mt,
    )
    
    print("Running COMPLETE GRAPH...")

    acs_cp = SolveTSPUsingACO(
        mode="ACS",
        colony_size=n_ants,
        alpha=0.1,
        beta=2,
        rho=0.1,
        pheromone_deposit_weight=1.0,
        initial_pheromone=1.0,
        steps=100,
        regions_info=regions_info,
        q0=0.9,
        complete=True
    )

    t2 = time.time()
    best_edges_cp, best_cost_cp = acs_cp.run()
    tsp_time_cp = time.time() - t2

    tour_regions_cp = edges_to_tour(best_edges_cp)
    global_path_cp = Boustrophedon_traverse_region(tour_regions_cp, regions_info, grid)

    total_free_cp, dup_count_cp, overlap_ratio_cp = compute_overlap(global_path_cp, grid)
    total_turns_cp, t90_cp, t180_cp = count_turns_detail(global_path_cp)

    # save figures
    plot_region_graph(
        regions_info, adj_true, tsp_cycle=tour_regions_cp,
        save_path=f"{case_dir}/tsp_graph_complete.png",
        title=f"TSP Graph COMPLETE – cost={best_cost_cp:.2f}",
    )
    plot_partition(
        grid, regions_info, path=global_path_cp,
        title=f"Coverage Complete Graph (overlap={overlap_ratio_cp*100:.2f}%)",
        save_path=f"{case_dir}/coverage_complete.png",
    )

    # Write CSV (global & local)
    append_csv(
        GLOBAL_CSV_COMPLETE,
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_cp, 2),
        tsp_time=round(tsp_time_cp, 2),
        tsp_path=list(best_edges_cp),
        overlap=f"{overlap_ratio_cp*100:.2f}%",
        turns=total_turns_cp,
        turns_90=t90_cp,
        turns_180=t180_cp,
        dup_cells=dup_count_cp,
        total_free=total_free_cp,
    )

    append_csv(
        os.path.join(case_dir, "result_complete.csv"),
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_cp, 2),
        tsp_time=round(tsp_time_cp, 2),
        tsp_path=list(best_edges_cp),
        overlap=f"{overlap_ratio_cp*100:.2f}%",
        turns=total_turns_cp,
        turns_90=t90_cp,
        turns_180=t180_cp,
        dup_cells=dup_count_cp,
        total_free=total_free_cp,
    )

    # -------------------------------------------------------------
    # ========================  B) CLOSURE  ========================
    # -------------------------------------------------------------
    print("Running CLOSURE...")

    # if ACS is None:
    #     print("[ERROR] ACS solver not available → skip closure TSP")
    #     return {"testcase": testcase_name}
    G_close = metric_closure_region_graph(adj_true)
    print(f"G_close: ", G_close)
    graph_c = Graph(G_close)
    acs_c = ACS(graph_c, n_ants=n_ants)

    t1 = time.time()
    best_edges_c, best_cost_c = acs_c.run()
    print(f"closure: {best_edges_c}")
    tsp_time_c = time.time() - t1

    tour_regions_c = edges_to_tour(best_edges_c)
    global_path_c = Boustrophedon_traverse_region(tour_regions_c, regions_info, grid)

    total_free_c, dup_count_c, overlap_ratio_c = compute_overlap(global_path_c, grid)
    total_turns_c, t90_c, t180_c = count_turns_detail(global_path_c)

    # save figures
    plot_region_graph(
        regions_info, adj_true, tsp_cycle=tour_regions_c,
        save_path=f"{case_dir}/tsp_graph_closure.png",
        title=f"TSP Graph CLOSURE – cost={best_cost_c:.2f}",
    )
    plot_partition(
        grid, regions_info, path=global_path_c,
        title=f"Coverage CLOSURE (overlap={overlap_ratio_c*100:.2f}%)",
        save_path=f"{case_dir}/coverage_closure.png",
    )

    # CSV global & local
    append_csv(
        GLOBAL_CSV_CLOSURE,
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_c, 2),
        tsp_time=round(tsp_time_c, 2),
        tsp_path=list(best_edges_c),
        overlap=f"{overlap_ratio_c*100:.2f}%",
        turns=total_turns_c,
        turns_90=t90_c,
        turns_180=t180_c,
        dup_cells=dup_count_c,
        total_free=total_free_c,
    )

    append_csv(
        os.path.join(case_dir, "result_closure.csv"),
        testcase=testcase_name,
        num_regions=len(regions_info),
        tsp_cost=round(best_cost_c, 2),
        tsp_time=round(tsp_time_c, 2),
        tsp_path=list(best_edges_c),
        overlap=f"{overlap_ratio_c*100:.2f}%",
        turns=total_turns_c,
        turns_90=t90_c,
        turns_180=t180_c,
        dup_cells=dup_count_c,
        total_free=total_free_c,
    )

    return {"testcase": testcase_name}


# --------------------------
def run_pipeline_on_grid_file(grid_path, n_ants=10):
    """
    Run CPP pipeline on an existing testcase.
    """
    print(f"\n=== Processing existing testcase: {grid_path} ===")

    case_dir = os.path.dirname(grid_path)

    res = run_coverage_pipeline(
        grid_path=grid_path,
        n_ants=n_ants,
        output_dir=case_dir,
    )

    print("Finished:", res["testcase"])
    return res


def run_all_old_testcases(root="testcase", n_ants=10):
    """
    Process all testcase/*/grid.txt
    """
    if not os.path.exists(root):
        print("No testcase directory found:", root)
        return

    entries = sorted(os.listdir(root))
    for entry in entries:
        case_dir = os.path.join(root, entry)
        grid_path = os.path.join(case_dir, "grid.txt")
        if os.path.isfile(grid_path):
            try:
                run_pipeline_on_grid_file(grid_path, n_ants=n_ants)
            except Exception as e:
                print(f"Error processing {grid_path}")
                traceback.print_exc()

def draw_chart():
    closure_df = pd.read_csv(GLOBAL_CSV_CLOSURE)
    multitour_df=pd.read_csv(GLOBAL_CSV_MULTITOUR)
    complete_df = pd.read_csv(GLOBAL_CSV_COMPLETE)
    closure_df["overlap"]=closure_df["overlap"].str.replace("%", "").astype(float)
    multitour_df["overlap"]=multitour_df["overlap"].str.replace("%", "").astype(float)
    complete_df["overlap"]=complete_df["overlap"].str.replace("%", "").astype(float)
    closure_df=closure_df.sort_values("testcase")
    multitour_df=multitour_df.sort_values("testcase")
    complete_df=complete_df.sort_values("testcase")
    testcases = closure_df["testcase"]

    n = len(testcases)
    bar_width = 0.35
    group_gap = 0.2

    # Tạo x positions cho mỗi nhóm
    x = np.arange(n) * (2 * bar_width + group_gap)

    # -------- Overlap --------
    plt.figure(figsize=(12,6))
    plt.bar(x - bar_width/2, closure_df["overlap"], width=bar_width, label="Closure")
    plt.bar(x + bar_width/2, multitour_df["overlap"], width=bar_width, label="Multi-tour", color="red")
    # plt.bar(x, complete_df["overlap"], width=bar_width, label="Complete-Graph", color="green")

    plt.xlabel("Testcase")
    plt.ylabel("Overlap (%)")
    plt.title("So sánh overlap giữa Closure, Multi-tour sử dụng Boustrophedon")
    plt.xticks(x, testcases, rotation=45, ha="right")
    plt.ylim(0,20)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_overlap_compare.png", dpi=300, bbox_inches='tight')
    plt.close()

    # -------- Turns --------
    plt.figure(figsize=(12,6))
    plt.bar(x - bar_width/2, closure_df["turns"], width=bar_width, label="Closure")
    plt.bar(x + bar_width/2, multitour_df["turns"], width=bar_width, label="Multi-tour", color="red")
    # plt.bar(x, complete_df["turns"], width=bar_width, label="Complete-Graph", color="green")

    plt.xlabel("Testcase")
    plt.ylabel("Turns")
    plt.title("So sánh turns giữa Closure và Multi-tour sử dụng Boustrophedon")
    plt.xticks(x, testcases, rotation=45, ha="right")
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_turns_compare.png", dpi=300, bbox_inches='tight')
    plt.close()
    
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def draw_chart_from_two_locations():
    file_d = r"D:\Specialized-Project-251\result_closure.csv"
    file_c = r"C:\Users\84854\Downloads\Specialized-Project-251\testcase\rectangle_4\result_closure.csv"

    df_d = pd.read_csv(file_d)
    df_c = pd.read_csv(file_c)

    for df in [df_d, df_c]:
        df["overlap"] = df["overlap"].str.replace("%", "").astype(float)
        df["turns"] = df["turns"].astype(float)

    all_testcases = sorted(set(df_d["testcase"]) | set(df_c["testcase"]))
    
    df_d = df_d.set_index("testcase").reindex(all_testcases, fill_value=0).reset_index()
    df_c = df_c.set_index("testcase").reindex(all_testcases, fill_value=0).reset_index()

    n = len(all_testcases)
    bar_width = 0.35
    group_gap = 0.2

    x = np.arange(n) * (2 * bar_width + group_gap)

    # -------- Overlap --------
    plt.figure(figsize=(12,6))
    plt.bar(x - bar_width/2, df_d["overlap"], width=bar_width, label="Boustrophedon")
    plt.bar(x + bar_width/2, df_c["overlap"], width=bar_width, label="LER", color="red")

    plt.xlabel("Testcase")
    plt.ylabel("Overlap (%)")
    plt.title("So sánh tỉ lệ trùng lặp khi kết hợp Closure với Boustrophedon và LER")
    plt.xticks(x, all_testcases, rotation=45, ha="right")
    plt.ylim(0, max(max(df_d["overlap"].max(), df_c["overlap"].max())*1.1, 25))
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_overlap_compare_DC.png", dpi=300, bbox_inches='tight')
    plt.close()

    # -------- Turns --------
    plt.figure(figsize=(12,6))
    plt.bar(x - bar_width/2, df_d["turns"], width=bar_width, label="Result D")
    plt.bar(x + bar_width/2, df_c["turns"], width=bar_width, label="Result C", color="red")

    plt.xlabel("Testcase")
    plt.ylabel("Turns")
    plt.title("So sánh số lần đổi hướng khi kết hợp Closure với Boustrophedon và LER")
    plt.xticks(x, all_testcases, rotation=45, ha="right")
    plt.ylim(0, max(max(df_d["turns"].max(), df_c["turns"].max())*1.1, 25))
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("chart_turns_compare_DC.png", dpi=300, bbox_inches='tight')
    plt.close()


    
# =====================================================================
if __name__ == "__main__":
    # --- Reset CSV before starting a new global run ---
    # for f in [GLOBAL_CSV_CLOSURE, GLOBAL_CSV_MULTITOUR, GLOBAL_CSV_COMPLETE]:
    #     if os.path.exists(f):
    #         os.remove(f)
    #         print(f"[RESET] Removed old CSV: {f}")

    # print("=== START PROCESSING OLD TESTCASES ===")
    # run_all_old_testcases(root="testcase", n_ants=10)
    # print("=== DONE ===")
    
    draw_chart()
    # draw_chart_from_two_locations()
