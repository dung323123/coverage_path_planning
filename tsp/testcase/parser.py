import math
import networkx as nx


#  GEO DISTANCE (TSPLIB OFFICIAL)
# ==========================================================
def geo_distance(c1, c2):
    RRR = 6378.388  # Earth radius used in TSPLIB

    def deg2rad(d):
        deg = int(d)
        min_ = d - deg
        return math.pi * (deg + 5.0 * min_ / 3.0) / 180.0

    lat1 = deg2rad(c1[0])
    lon1 = deg2rad(c1[1])
    lat2 = deg2rad(c2[0])
    lon2 = deg2rad(c2[1])

    q1 = math.cos(lon1 - lon2)
    q2 = math.cos(lat1 - lat2)
    q3 = math.cos(lat1 + lat2)

    dij = int(RRR * math.acos(0.5 * ((1 + q1) * q2 - (1 - q1) * q3)) + 1)
    return dij

#  ATT (Pseudo-Euclidean) DISTANCE
# ==========================================================
def att_distance(c1, c2):
    xd = c1[0] - c2[0]
    yd = c1[1] - c2[1]
    rij = math.sqrt((xd * xd + yd * yd) / 10.0)
    tij = int(rij + 0.5)
    return tij if tij >= rij else tij + 1

#  MAIN PARSER – GIỮ NGUYÊN SIGNATURE
# ==========================================================
def parse_tsplib_to_networkx(path):
    """
    Parse TSPLIB file.
    Support:
        EXPLICIT:
            FULL_MATRIX
            LOWER_DIAG_ROW
            LOWER_ROW
            UPPER_DIAG_ROW
            UPPER_ROW
        EUC_2D
        CEIL_2D
        GEO
        ATT
    Return: G, matrix, coords
    """

    with open(path, "r") as f:
        lines = [line.strip() for line in f]

    name = None
    dimension = None
    ew_type = None
    ew_format = None

    coords = {}
    weight_values = []
    parsing_weights = False
    parsing_coords = False
    parsing_display = False

    # ---------- PASS 1: đọc header ----------
    for line in lines:
        if line.startswith("NAME"):
            name = line.split(":")[1].strip()

        elif line.startswith("DIMENSION"):
            dimension = int(line.split(":")[1].strip())

        elif line.startswith("EDGE_WEIGHT_TYPE"):
            ew_type = line.split(":")[1].strip()

        elif line.startswith("EDGE_WEIGHT_FORMAT"):
            ew_format = line.split(":")[1].strip()

    # ---------- PASS 2: đọc sections ----------
    for line in lines:

        # 1) WEIGHTS
        if line.startswith("EDGE_WEIGHT_SECTION"):
            parsing_weights = True
            continue

        if parsing_weights:
            if (
                line.startswith("EOF")
                or line.startswith("DISPLAY_DATA_SECTION")
                or line.startswith("NODE_COORD_SECTION")
            ):
                parsing_weights = False
                if line.startswith("DISPLAY_DATA_SECTION"):
                    parsing_display = True
                if line.startswith("NODE_COORD_SECTION"):
                    parsing_coords = True
                continue

            nums = list(map(float, line.split()))
            weight_values.extend(nums)
            continue

        # 2) COORD SECTION
        if line.startswith("NODE_COORD_SECTION"):
            parsing_coords = True
            continue

        if parsing_coords:
            if line.startswith("EOF"):
                break
            parts = line.split()
            if len(parts) >= 3:
                idx = int(parts[0])
                coords[idx] = (float(parts[1]), float(parts[2]))
            continue

        # 3) DISPLAY SECTION
        if line.startswith("DISPLAY_DATA_SECTION"):
            parsing_display = True
            continue

        if parsing_display:
            if line.startswith("EOF"):
                break
            parts = line.split()
            if len(parts) == 3:
                idx = int(parts[0])
                coords[idx] = (float(parts[1]), float(parts[2]))
            continue

    #  BUILD DISTANCE MATRIX (n×n)
    # ======================================================
    n = dimension
    matrix = [[0] * n for _ in range(n)]

    # ------------- CASE 1: EXPLICIT ----------------------
    if ew_type == "EXPLICIT":
        idx = 0

        # FULL MATRIX
        if ew_format == "FULL_MATRIX":
            for i in range(n):
                for j in range(n):
                    matrix[i][j] = weight_values[idx]
                    idx += 1

        # LOWER_DIAG_ROW: line i contains j = 0..i
        elif ew_format == "LOWER_DIAG_ROW":
            for i in range(n):
                for j in range(i + 1):
                    w = weight_values[idx]
                    idx += 1
                    matrix[i][j] = matrix[j][i] = w

        # LOWER_ROW: line i contains j = 0..i-1
        elif ew_format == "LOWER_ROW":
            for i in range(n):
                for j in range(i):
                    w = weight_values[idx]
                    idx += 1
                    matrix[i][j] = matrix[j][i] = w

        # UPPER_DIAG_ROW: line i contains j = i..n-1
        elif ew_format == "UPPER_DIAG_ROW":
            for i in range(n):
                for j in range(i, n):
                    w = weight_values[idx]
                    idx += 1
                    matrix[i][j] = matrix[j][i] = w

        # UPPER_ROW: line i contains j = i+1..n-1
        elif ew_format == "UPPER_ROW":
            for i in range(n):
                for j in range(i + 1, n):
                    w = weight_values[idx]
                    idx += 1
                    matrix[i][j] = matrix[j][i] = w

        else:
            raise NotImplementedError(f"EDGE_WEIGHT_FORMAT {ew_format} not supported.")

    # ------------- CASE 2: EUC_2D -------------------------
    elif ew_type == "EUC_2D":
        for i in range(1, n + 1):
            x1, y1 = coords[i]
            for j in range(i + 1, n + 1):
                x2, y2 = coords[j]
                dist = int(round(math.dist((x1, y1), (x2, y2))))
                matrix[i-1][j-1] = matrix[j-1][i-1] = dist

    # ------------- CASE 3: CEIL_2D -------------------------
    elif ew_type == "CEIL_2D":
        for i in range(1, n + 1):
            x1, y1 = coords[i]
            for j in range(i + 1, n + 1):
                x2, y2 = coords[j]
                dist = int(math.ceil(math.dist((x1, y1), (x2, y2))))
                matrix[i-1][j-1] = matrix[j-1][i-1] = dist

    # ------------- CASE 4: GEO -----------------------------
    elif ew_type == "GEO":
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                dij = geo_distance(coords[i], coords[j])
                matrix[i-1][j-1] = matrix[j-1][i-1] = dij

    # ------------- CASE 5: ATT -----------------------------
    elif ew_type == "ATT":
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                dij = att_distance(coords[i], coords[j])
                matrix[i-1][j-1] = matrix[j-1][i-1] = dij

    else:
        raise NotImplementedError(f"EDGE_WEIGHT_TYPE {ew_type} not supported.")

    #  BUILD NETWORKX GRAPH 
    # ======================================================
    G = nx.Graph(name=name)

    for v in range(1, n + 1):
        if v in coords:
            G.add_node(v, pos=coords[v])
        else:
            G.add_node(v)

    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(i+1, j+1, weight=float(matrix[i][j]))

    return G, matrix, coords


#  PARSE OPT TOUR 
# ==========================================================
def parse_opt_tour(path):
    tour = []
    in_tour = False

    with open(path, "r") as f:
        for line in f:
            line = line.strip()

            if line.startswith("TOUR_SECTION"):
                in_tour = True
                continue

            if in_tour:
                if line.startswith("-1") or line.startswith("EOF"):
                    break
                parts = line.split()
                for p in parts:
                    if p == "-1":
                        break
                    tour.append(int(p))

    return tour


#  COMPUTE TOUR COST (giữ nguyên)
# ==========================================================
def tour_cost(G, tour):
    cost = 0
    n = len(tour)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]
        cost += G[a][b]["weight"]
    return cost


#  LOADER (GIỮ NGUYÊN 100% CHỮ KÝ + LOGIC)
def load_tsplib_with_opt(tsp_path, opt_path):
    G, matrix, coords = parse_tsplib_to_networkx(tsp_path)
    opt_tour = parse_opt_tour(opt_path)
    opt_cost = tour_cost(G, opt_tour)
    return G, opt_tour, opt_cost
