import networkx as nx
from typing import Tuple, List

from traverse.comb import comb_region_path
from shortest_path.dijkstra import best_corner_to_enter

def build_cell_graph(grid):
    """
    Build 4-connected graph từ binary grid.
    """
    H, W = grid.shape
    G = nx.Graph()

    for y in range(H):
        for x in range(W):
            if grid[y, x] == 1:
                continue
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx_, ny_ = x + dx, y + dy
                if 0 <= nx_ < W and 0 <= ny_ < H and grid[ny_, nx_] == 0:
                    G.add_edge((x,y),(nx_,ny_), weight=1.0)

    return G


def traverse_regions(tour_regions, region_info, grid):
    """
    Thực hiện coverage theo thứ tự region:
        - Dijkstra nhảy vào region
        - Comb coverage bên trong region
    Trả về global_path.
    """
    cell_graph = build_cell_graph(grid)

    # Start từ corner đầu tiên của region đầu tiên
    start_region = tour_regions[0]
    start_corner = region_info[start_region]["corners"][0]
    cur_cell = start_corner

    global_path = [cur_cell]

    for rid in tour_regions:
        rect = region_info[rid]["rect"]
        corners = region_info[rid]["corners"]

        # (1) vào region
        best_corner, jump_path, _ = best_corner_to_enter(cell_graph, cur_cell, corners)

        if jump_path[0] == global_path[-1]:
            global_path.extend(jump_path[1:])
        else:
            global_path.extend(jump_path)

        # (2) comb traverse
        region_path = comb_region_path(rect, best_corner)
        if region_path[0] == global_path[-1]:
            global_path.extend(region_path[1:])
        else:
            global_path.extend(region_path)

        cur_cell = region_path[-1]

    return global_path


def edges_to_tour(edge_list: List[Tuple[int, int]]) -> List[int]:
    """
    Convert edge list ACS [(u,v),(v,w)...] → Hamiltonian tour [u,v,w,...].
    Assumes edges tạo thành 1 chu trình (metric closure đảm bảo connected).
    """
    if not edge_list:
        return []

    adj = {}
    for u, v in edge_list:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    # Start from any node
    start = edge_list[0][0]

    visited = {start}
    tour = [start]
    cur = start

    while True:
        nxt = None
        for x in adj[cur]:
            if x not in visited:
                nxt = x
                break
        if nxt is None:
            break

        visited.add(nxt)
        tour.append(nxt)
        cur = nxt

    return tour

