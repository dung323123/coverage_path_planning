import random
from typing import Dict, Hashable

EPS = 1e-15


def choose_wheel(probabilities: Dict[Hashable, float]):
    """
    Roulette-wheel selection.
    Nếu tổng xác suất <= 0 (do underflow) thì fallback: random uniform.
    """
    if not probabilities:
        raise ValueError("choose_wheel: probabilities dict is empty.")

    total = sum(probabilities.values())

    # Vá numeric: nếu total ~= 0, coi như không có thông tin → chọn ngẫu nhiên
    if total <= EPS:
        return random.choice(list(probabilities.keys()))

    r = random.random() * total
    cumulative = 0.0

    for node, prob in probabilities.items():
        cumulative += prob
        if r <= cumulative:
            return node

    # Fallback do sai số float
    return list(probabilities.keys())[-1]


def nearest_neighbor_length(G):
    """
    Tính độ dài tour theo heuristic nearest neighbor để lấy Lnn.
    G là Graph wrapper (class Graph).
    """
    nodes = list(G.G.nodes())
    if not nodes:
        return 0.0

    start = nodes[0]
    tour = [start]
    unvisited = set(nodes)
    unvisited.remove(start)
    total = 0.0
    current = start

    while unvisited:
        nxt = min(unvisited, key=lambda v: G.get_weight(current, v))
        total += G.get_weight(current, nxt)
        tour.append(nxt)
        unvisited.remove(nxt)
        current = nxt

    # quay về start
    total += G.get_weight(current, start)
    return total
