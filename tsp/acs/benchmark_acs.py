import time
import csv
import numpy as np

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from testcase.parser import load_tsplib_with_opt
from acs import ACS
from graph import Graph


# ======================================================
# CHẠY 1 TESTCASE NHIỀU TRIALS
# ======================================================
def run_case(name, tsp_path, opt_path, trials=15, max_iter=2500):

    print(f"\n==== RUNNING TESTCASE: {name} ====")

    g, opt_tour, opt_cost = load_tsplib_with_opt(tsp_path, opt_path)

    costs = []
    errors = []
    times = []

    for trial in range(1, trials + 1):
        graph = Graph(g)
        acs = ACS(graph)

        t1 = time.time()
        path, cost = acs.run(iterations=max_iter, patience=100)
        t2 = time.time()

        elapsed = t2 - t1
        times.append(elapsed)

        # error (%) so với optimal
        error = (cost - opt_cost) / opt_cost * 100
        errors.append(error)

        costs.append(cost)

        print(
            f"[{name}] Trial {trial:02d}: "
            f"cost={cost}, error={error:.3f}%, time={elapsed:.4f}s"
        )

    result = {
        "name": name,
        "optimal_cost": round(opt_cost, 2),

        # TIME (seconds)
        "time_avg": round(np.mean(times), 2),
        "time_best": round(np.min(times), 2),
        "time_worst": round(np.max(times), 2),

        # PATH ERROR (% so với optimal)
        "err_avg": round(np.mean(errors), 2),
        "err_best": round(np.min(errors), 2),
        "err_worst": round(np.max(errors), 2),
    }


    return result


# ======================================================
# APPEND CSV (KHÔNG GHI ĐÈ)
# ======================================================
def append_csv(result, out_file="acs_results.csv"):

    header = [
        "testcase",
        "optimal_cost",

        "time_avg", "time_best", "time_worst",
        "err_avg", "err_best", "err_worst"
    ]

    file_exists = os.path.isfile(out_file)

    with open(out_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)

        # Nếu file chưa tồn tại → ghi header
        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "testcase": result["name"],
            "optimal_cost": result["optimal_cost"],

            "time_avg": result["time_avg"],
            "time_best": result["time_best"],
            "time_worst": result["time_worst"],

            "err_avg": result["err_avg"],
            "err_best": result["err_best"],
            "err_worst": result["err_worst"],
        })

    print(f"✅ Result appended → {out_file}")


# ======================================================
# MAIN: BẠN CHỈNH TAY TESTCASE Ở ĐÂY
# ======================================================
if __name__ == "__main__":


    TEST_NAME = "gr120"
    TSP_PATH = "../testcase/" + TEST_NAME + "/" + TEST_NAME + ".tsp"
    OPT_PATH = "../testcase/"+TEST_NAME + "/" + TEST_NAME +".opt.tour"

    TRIALS = 20
    MAX_ITER = 2500

    # ============================
    # RUN
    # ============================
    result = run_case(
        name=TEST_NAME,
        tsp_path=TSP_PATH,
        opt_path=OPT_PATH,
        trials=TRIALS,
        max_iter=MAX_ITER
    )

    append_csv(result, out_file="acs_results.csv")
