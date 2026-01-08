import time
import csv
import numpy as np
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from testcase.parser import load_tsplib_with_opt
from graph import Graph
from haca2 import HACA2


# ========================================
#   BENCHMARK HACA2 — BÁM SÁT PAPER + TSP METRICS
# ========================================
def run_case_haca2(name, tsp_path, opt_path,
                   trials=5, max_generations=1000):

    # Load TSPLIB instance
    g, opt_tour, opt_cost = load_tsplib_with_opt(tsp_path, opt_path)
    N = len(g.nodes())

    # === Metrics from paper ===
    BPC = float("inf")          # best path cost (fitness)
    PC_list = []                # list of fitness
    succ_count = 0              # success count
    times = []                  # runtime per trial

    # === TSP-based metrics ===
    best_weight = float("inf")  # best actual weight Ci
    weight_list = []            # list Ci
    visited_ratios = []         # Vi/N
    weight_gaps = []            # (Ci - opt_cost)/opt_cost * 100
    is_hamilton_list = []

    for trial in range(1, trials + 1):
        graph = Graph(g)
        haca = HACA2(graph, max_generations=max_generations)

        t1 = time.time()
        best_path, best_fitness = haca.run()
        t2 = time.time()
        elapsed = t2 - t1
        times.append(elapsed)

        # --- PAPER METRICS ---
        PC_list.append(best_fitness)
        if best_fitness < BPC:
            BPC = best_fitness

        # --- TSP METRICS ---
        # Compute actual weight Ci
        Ci = 0
        for u, v in zip(best_path[:-1], best_path[1:]):
            if g.has_edge(u, v):
                Ci += g[u][v]["weight"]

        weight_list.append(Ci)
        if Ci < best_weight:
            best_weight = Ci

        Vi = len(set(best_path))       # number of unique visited nodes
        visited_ratios.append(Vi / N)

        gap = (Ci - opt_cost) / opt_cost * 100
        weight_gaps.append(gap)

        # check Hamiltonian cycle
        is_hamilton = (Vi == N and best_path[0] == best_path[-1])
        is_hamilton_list.append(is_hamilton)

        if is_hamilton and abs(Ci - opt_cost) < 1e-6:
            succ_count += 1

        print(
            f"[{name}] Trial {trial:02d}: "
            f"Fitness={best_fitness:.5f}, "
            f"Weight={Ci:.2f}, "
            f"Visited={Vi}/{N}, "
            f"W-gap={gap:.2f}%, "
            f"Hamilton={is_hamilton}, "
            f"time={elapsed:.3f}s"
        )

    # ---- PAPER STATISTICS ----
    AvePC = np.mean(PC_list)
    AvePCGap = (AvePC - BPC) / BPC * 100 if BPC > 0 else 0
    CLSuccRate = succ_count / trials * 100

    # ---- TSP STATISTICS ----
    avg_visited = np.mean(visited_ratios)
    avg_weight = np.mean(weight_list)
    avg_weight_gap = np.mean(weight_gaps)
    hamilton_rate = 100 * np.mean(is_hamilton_list)

    result = {
        # BASIC INFO
        "testcase": name,
        "optimal_cost": opt_cost,

        # PAPER METRICS
        "BPC(Lkopt)": BPC,
        "AvePC(Lkopt)": AvePC,
        "AvePCGap(%)": AvePCGap,
        "CLSuccRate(%)": CLSuccRate,

        # TSP METRICS
        "Best_Weight": best_weight,
        "Avg_Weight": avg_weight,
        "Avg_WeightGap(%)": avg_weight_gap,
        "Avg_Visited_Ratio(%)": avg_visited * 100,
        "Hamilton_Rate(%)": hamilton_rate,

        # TIME
        "time_avg": np.mean(times),
        "time_best": np.min(times),
        "time_worst": np.max(times),
    }

    print("\n=== SUMMARY ===")
    for k,v in result.items():
        print(f"{k}: {v}")
    print("====================\n")

    return result



# ========================================
#   CSV EXPORT
# ========================================
def write_csv(results, out_file="haca2_metrics.csv"):
    header = list(results[0].keys())

    with open(out_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\nCSV exported → {out_file}")



if __name__ == "__main__":
    
    TEST_NAME = 'att48'
    tsp = f"../testcase/{TEST_NAME}/{TEST_NAME}.tsp"
    opt = f"../testcase/{TEST_NAME}/{TEST_NAME}.opt.tour"

    results = []
    results.append(run_case_haca2(TEST_NAME, tsp, opt))
    write_csv(results)
