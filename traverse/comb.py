"""
COMB (boustrophedon) traversal cho 1 sub-region hình chữ nhật.
"""

from typing import List, Tuple


def comb_region_path(rect: Tuple[int, int, int, int],
                     start_corner: Tuple[int, int]) -> List[Tuple[int, int]]:
    """
    rect = (x0, y0, w, h)
    start_corner = (x, y) — 1 trong 4 góc.

    Return: path cell-level bao phủ toàn bộ rect.
    """

    x0, y0, w, h = rect
    start_corner = tuple(start_corner)

    # Gán corner → ký hiệu
    corners = {
        (x0, y0): "TL",
        (x0 + w - 1, y0): "TR",
        (x0, y0 + h - 1): "BL",
        (x0 + w - 1, y0 + h - 1): "BR",
    }
    if start_corner not in corners:
        raise ValueError("start_corner không thuộc rect")

    mode = corners[start_corner]
    path = []

    # ========================
    # CASE 1: quét theo ngang
    # ========================
    if w >= h:
        y_seq = (range(y0, y0 + h) if mode in ("TL", "TR")
                 else range(y0 + h - 1, y0 - 1, -1))

        for idx, yy in enumerate(y_seq):
            if mode in ("TL", "BL"):
                xs = range(x0, x0 + w) if idx % 2 == 0 else range(x0 + w - 1, x0 - 1, -1)
            else:
                xs = range(x0 + w - 1, x0 - 1, -1) if idx % 2 == 0 else range(x0, x0 + w)

            for xx in xs:
                path.append((xx, yy))

    # ========================
    # CASE 2: quét theo dọc
    # ========================
    else:
        x_seq = (range(x0, x0 + w) if mode in ("TL", "BL")
                 else range(x0 + w - 1, x0 - 1, -1))

        for idx, xx in enumerate(x_seq):
            if mode in ("TL", "TR"):
                ys = range(y0, y0 + h) if idx % 2 == 0 else range(y0 + h - 1, y0 - 1, -1)
            else:
                ys = range(y0 + h - 1, y0 - 1, -1) if idx % 2 == 0 else range(y0, y0 + h)

            for yy in ys:
                path.append((xx, yy))

    # đảm bảo start_corner là điểm đầu tiên
    if path[0] != start_corner:
        path.reverse()
        if path[0] != start_corner:
            raise RuntimeError("Không align start_corner.")

    return path
