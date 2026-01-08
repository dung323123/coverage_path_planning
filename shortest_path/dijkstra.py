"""
Dijkstra utilities cho grid-graph.
"""

import networkx as nx


def dijkstra_path(G: nx.Graph, start, goal):
    """Return (path, cost) theo weight='weight'"""
    path = nx.shortest_path(G, start, goal, weight="weight")
    cost = sum(G[u][v]["weight"] for u, v in zip(path, path[1:]))
    return path, cost


def best_corner_to_enter(cell_graph, cur_cell, corners):
    """
    Chọn corner nào rẻ nhất để đi vào region.
    Return: (corner, path, cost)
    """
    best_corner = None
    best_path = None
    best_cost = float("inf")

    for c in corners:
        if c == cur_cell:
            path, cost = [cur_cell], 0.0
        else:
            path, cost = dijkstra_path(cell_graph, cur_cell, c)

        if cost < best_cost:
            best_cost = cost
            best_corner = c
            best_path = path

    return best_corner, best_path, best_cost
