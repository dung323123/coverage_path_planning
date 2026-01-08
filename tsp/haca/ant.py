import random
from typing import List, Any


class Ant:
    """
    Ant cho Hybrid HACA-ACS (mục tiêu A):

    - Khi acs_mode == False:
        + Dùng luật HACA-2 gốc trên tập Jc / Juc:
            * Jc(r): các đỉnh chưa thăm, có cạnh với r
            * Juc(r): các đỉnh chưa thăm, không có cạnh với r (sparse fallback)
            * p <= q: exploitation -> chọn v có pheromone lớn nhất
            * p >  q: exploration  -> random trong Jc
            * Nếu Jc rỗng -> random trong Juc

    - Khi acs_mode == True (sau khi đã tìm được ít nhất 1 Hamiltonian):
        + Dùng luật kiểu ACS/TSP trên tập J_unvisited:
            * chỉ chọn trong các đỉnh CHƯA THĂM và KỀ với r
            * giá trị desirability: tau^alpha * (1/d)^beta
            * p <= q: exploitation -> argmax desirability
            * p >  q: exploration  -> roulette-wheel theo desirability

    - EFS (enforce_mode=True):
        + Hạn chế candidate còn các node có last_used_gen nhỏ nhất
          (node lâu rồi chưa xuất hiện trong best_path).

    - Path được xây như sau:
        + Luôn bắt đầu từ start
        + Luôn cố gắng chọn node chưa thăm cho đến khi unvisited rỗng
        + Sau đó nếu có cạnh quay về start, đóng chu trình Hamiltonian.
    """

    def __init__(
        self,
        graph_wrapper,
        start_node: Any,
        q: float,
        rng: random.Random,
        local_update_edge,
        acs_alpha: float = 1.0,
        acs_beta: float = 2.0,
    ):
        self.graph_wrapper = graph_wrapper
        self.G = graph_wrapper.G
        self.start = start_node
        self.q = q
        self.rng = rng
        self.local_update_edge = local_update_edge
        self.acs_alpha = acs_alpha
        self.acs_beta = acs_beta

        self.path: List[Any] = []
        self.cost: float = 0.0
        self.fitness: float = float("inf")

    # ---------------------------------------------------------
    # HACA-style bước chọn tiếp theo (pheromone only)
    # ---------------------------------------------------------
    def _choose_next_haca(self, current, unvisited, enforce_mode, last_used_gen):
        # Jc: neighbors & unvisited
        Jc = [v for v in unvisited if self.G.has_edge(current, v)]
        Juc = [v for v in unvisited if not self.G.has_edge(current, v)]

        if not Jc and not Juc:
            return None

        # Nếu có Jc, chọn trong Jc, else fallback Juc
        if Jc:
            if enforce_mode:
                # Jm(r): node lâu rồi chưa dùng
                min_gen = min(last_used_gen.get(v, 0) for v in Jc)
                candidates = [v for v in Jc if last_used_gen.get(v, 0) == min_gen]
            else:
                candidates = Jc

            p = self.rng.random()
            if p <= self.q:
                # exploitation: max pheromone
                best_tau = -1.0
                best_v = None
                for v in candidates:
                    tau = self.graph_wrapper.get_pheromone(current, v)
                    if tau > best_tau:
                        best_tau = tau
                        best_v = v
                return best_v
            else:
                # exploration
                return self.rng.choice(candidates)
        else:
            # Không có neighbor chưa thăm -> chọn từ Juc
            return self.rng.choice(Juc)

    # ---------------------------------------------------------
    # ACS-style bước chọn tiếp theo (tau^alpha * (1/d)^beta)
    # ---------------------------------------------------------
    def _choose_next_acs(self, current, unvisited, enforce_mode, last_used_gen):
        # Chỉ chọn trong neighbors & unvisited (TSP style)
        J = [v for v in unvisited if self.G.has_edge(current, v)]
        if not J:
            # Nếu vì lý do nào đó không có neighbor chưa thăm
            return None

        if enforce_mode:
            min_gen = min(last_used_gen.get(v, 0) for v in J)
            J = [v for v in J if last_used_gen.get(v, 0) == min_gen]

        # Tính desirability = tau^alpha * (1/d)^beta
        values = []
        for v in J:
            tau = self.graph_wrapper.get_pheromone(current, v)
            w = self.graph_wrapper.get_weight(current, v)
            eta = 1.0 / (w + 1e-9)
            val = (tau ** self.acs_alpha) * (eta ** self.acs_beta)
            values.append(val)

        # Nếu tất cả đều bằng 0 (edge quá tệ), fallback random
        if all(v <= 0 for v in values):
            return self.rng.choice(J)

        p = self.rng.random()
        if p <= self.q:
            # exploitation: argmax value
            idx = max(range(len(J)), key=lambda i: values[i])
            return J[idx]
        else:
            # exploration: roulette wheel
            s = sum(values)
            probs = [v / s for v in values]
            r = self.rng.random()
            cum = 0.0
            for v, p_i in zip(J, probs):
                cum += p_i
                if r <= cum:
                    return v
            return J[-1]

    # ---------------------------------------------------------
    # Construct solution (hybrid HACA/ACS)
    # ---------------------------------------------------------
    def construct_solution(self, enforce_mode: bool, last_used_gen: dict, acs_mode: bool):
        self.path = [self.start]
        self.cost = 0.0

        unvisited = set(self.G.nodes())
        unvisited.remove(self.start)
        current = self.start

        while unvisited:
            if acs_mode:
                next_node = self._choose_next_acs(current, unvisited, enforce_mode, last_used_gen)
            else:
                next_node = self._choose_next_haca(current, unvisited, enforce_mode, last_used_gen)

            if next_node is None:
                break

            # cập nhật cost & local pheromone nếu có cạnh thật
            if self.G.has_edge(current, next_node):
                self.local_update_edge(current, next_node)
                self.cost += self.graph_wrapper.get_weight(current, next_node)

            self.path.append(next_node)
            if next_node in unvisited:
                unvisited.remove(next_node)
            current = next_node

        # cố gắng đóng Hamiltonian cycle
        if self.G.has_edge(current, self.start):
            self.local_update_edge(current, self.start)
            self.cost += self.graph_wrapper.get_weight(current, self.start)
            self.path.append(self.start)
