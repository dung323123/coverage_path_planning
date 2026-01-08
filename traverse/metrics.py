"""
Các metric:
  - Đếm số lần quay đầu (90° / 180°).
  - Tính overlap của đường đi trên grid.
"""

import math
from typing import List, Tuple
from collections import Counter
import numpy as np


# TURN METRICS
# ===========================

def _dir(a, b):
    return (b[0] - a[0], b[1] - a[1])


def _turn_angle(v1, v2):
    ax, ay = v1
    bx, by = v2
    if (ax, ay) == (0, 0) or (bx, by) == (0, 0):
        return 0

    la = math.hypot(ax, ay)
    lb = math.hypot(bx, by)
    ax /= la; ay /= la
    bx /= lb; by /= lb

    dot = max(-1.0, min(1.0, ax * bx + ay * by))
    deg = abs(math.degrees(math.acos(dot)))

    if deg < 1e-6:
        return 0
    return 180 if abs(deg - 180) < 1e-6 else 90


def count_turns_detail(path: List[Tuple[int, int]]):
    """
    Trả về:
      - total_turns
      - turns_90
      - turns_180
    """
    if len(path) < 3:
        return 0, 0, 0

    total = t90 = t180 = 0
    prev = _dir(path[0], path[1])

    for i in range(1, len(path)-1):
        cur = _dir(path[i], path[i+1])
        ang = _turn_angle(prev, cur)

        if ang != 0:
            total += 1
        if ang == 90:
            t90 += 1
        elif ang == 180:
            t180 += 1

        prev = cur

    return total, t90, t180


# OVERLAP METRICS
def compute_overlap(path: List[Tuple[int, int]],
                    grid: np.ndarray):
    """
    Return:
      total_free, dup_count, overlap_ratio
    """
    total_free = int((grid == 0).sum())
    counter = Counter(path)
    dup = sum(max(0, v - 1) for v in counter.values())
    ratio = dup / total_free if total_free else 0.0
    return total_free, dup, ratio
