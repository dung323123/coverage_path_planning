from enum import Enum
import math
from typing import List, Dict

from boustrophedon_cellular_decomposition.bcd import Cell


class GraphType(Enum):
    COMPLETED = 1
    ADJACENCY = 2
    VIRTUAL_EDGE = 3

def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def makeGraph(
    regions_info: Dict[int, Cell],
    type: GraphType
) -> Dict[int, Dict[int, float]]:
    """
    Build an adjacency graph between Boustrophedon cells.

    Graph types:
    - COMPLETED:
        Fully connected graph. Every pair of cells has an edge with
        weight equal to Euclidean distance between centers.

    - ADJACENCY:
        Only adjacent cells have edges.
        Non-adjacent pairs have weight = infinity (∞).

    - VIRTUAL_EDGE:
        Adjacent cells use real distance.
        Non-adjacent pairs use a virtual edge with small weight:
            1e-3 * Euclidean distance.

    Args:
        regions_info (dict[int, Cell]):
            List of Boustrophedon cells.
        type (GraphType):
            Graph construction mode.

    Returns:
        dict[int, dict[int, float]]:
            Weighted adjacency map.
            cost[i][j] = cost from cell i to cell j
    """

    cost: Dict[int, Dict[int, float]] = {}

    # --------------------------------------------------
    # Helper: adjacency check (simple geometric rule)
    # --------------------------------------------------
    def is_adjacent(c1: Cell, c2: Cell) -> bool:
        """
        Two cells are adjacent if they touch in x-direction
        and overlap in y-direction.
        """
        if c1 is None or c2 is None: return False
        # touching vertically
        if c1.max_x + 1 == c2.min_x or c2.max_x + 1 == c1.min_x:
            y1_min, y1_max = min(c1.left), max(c1.left)
            y2_min, y2_max = min(c2.right), max(c2.right)
            return min(y1_max, y2_max) > max(y1_min, y2_min)
        return False

    # --------------------------------------------------
    # Build graph
    # --------------------------------------------------
    keys = [k for k in regions_info.keys() if k!=0]
    for i in keys:
        cost[i] = {}
        for j in keys:
            if i == j:
                continue

            distance = euclidean(regions_info[i].center, regions_info[j].center)

            if type == GraphType.COMPLETED:
                cost[i][j] = distance

            elif type == GraphType.ADJACENCY:
                if is_adjacent(regions_info[i], regions_info[j]):
                    cost[i][j] = distance
                else:
                    cost[i][j] = float("inf")

            elif type == GraphType.VIRTUAL_EDGE:
                if is_adjacent(regions_info[i], regions_info[j]):
                    cost[i][j] = distance
                else:
                    cost[i][j] = 1e-3 * distance

    return cost    