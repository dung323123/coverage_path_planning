import random
from tsp.utils import choose_wheel, EPS


class Ant:

    def __init__(
        self,
        graph,             # Graph object
        alpha=0.1,         # global evaporation (không dùng trực tiếp ở Ant, nhưng giữ cho đồng bộ)
        p=0.1,             # local update rate
        beta=2,            # heuristic exponent
        init_node=1,
        q0=0.9             # exploitation threshold
    ):
        self.G = graph
        self.alpha = alpha
        self.p = p
        self.beta = beta
        self.init_node = init_node
        self.current_node = init_node
        self.q0 = q0

        self.has_not_visited = list(self.G.G.nodes())
        self.has_not_visited.remove(init_node)

        self.total_cost = 0.0
        self.path = []  # list of (u, v)

    # -------------------------------------------------------
    def total_cost_pheromone(self):
        """
        Tổng ∑ τ_ij * (η_ij^β) cho tất cả node chưa thăm.
        Vá numeric:
        - Nếu weight <= 0 → thay bằng 1e-12 để tránh chia 0.
        """
        total = 0.0
        for node in self.has_not_visited:
            tau = self.G.get_pheromone(self.current_node, node)

            w = self.G.get_weight(self.current_node, node)
            if w <= 0.0:
                w = 1e-12  # tránh chia 0
            inv_d = 1.0 / w
            total += tau * (inv_d ** self.beta)

        return total

    # CHỌN NODE KẾ TIẾP
    # -------------------------------------------------------
    def choose_next_node(self):
        total = self.total_cost_pheromone()

        if total <= EPS or not self.has_not_visited:
            next_node = random.choice(self.has_not_visited)
        else:
            # Tính probabilities theo công thức ACS
            probabilities = {}
            for node in self.has_not_visited:
                tau = self.G.get_pheromone(self.current_node, node)

                w = self.G.get_weight(self.current_node, node)
                if w <= 0.0:
                    w = 1e-12

                inv_d = 1.0 / w
                probabilities[node] = (tau * (inv_d ** self.beta)) / total

            q = random.random()
            if q <= self.q0:
                # Exploitation: chọn node có probability cao nhất
                next_node = max(probabilities, key=probabilities.get)
            else:
                # Exploration: roulette wheel selection
                next_node = choose_wheel(probabilities)

        # LOCAL UPDATE trước khi di chuyển
        self.local_update(self.current_node, next_node)

        # Cập nhật đường đi, chi phí
        self.path.append((self.current_node, next_node))
        self.total_cost += self.G.get_weight(self.current_node, next_node)

        # Move
        self.current_node = next_node
        self.has_not_visited.remove(next_node)

    # -------------------------------------------------------
    def local_update(self, u, v):
        """
        LOCAL UPDATE (Dorigo 1997)
        """
        old_tau = self.G.get_pheromone(u, v)
        tau0 = self.G.init_pheromone

        new_tau = (1.0 - self.p) * old_tau + self.p * tau0
        self.G.set_pheromone(u, v, new_tau)
