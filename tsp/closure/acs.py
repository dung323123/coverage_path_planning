import random
from tsp.closure.ant import Ant
from tsp.utils import nearest_neighbor_length, EPS


class ACS:

    def __init__(
        self,
        G,                          # Graph wrapper (class Graph)
        beta=2,                     # heuristic exponent
        q0=0.9,                     # exploitation threshold
        alpha=0.1,                  # global evaporation
        p=0.1,                      # local update rate ρ
        n_ants=10                   # num ants
    ):
        self.G = G
        self.beta = beta
        self.q0 = q0
        self.alpha = alpha
        self.p = p
        self.n_ants = n_ants

        # Khởi tạo tau0 theo paper:
        n = len(self.G.G.nodes())
        Lnn = nearest_neighbor_length(self.G)

        if n == 0 or Lnn <= 0.0:
            tau0 = 0.1  # fallback 
        else:
            tau0 = 1.0 / (n * Lnn)

        self.G.init_pheromone = tau0

        # set t0 cho tất cả edges
        for u, v in self.G.G.edges():
            self.G.set_pheromone(u, v, tau0)

        # global best
        self.best_cost = float("inf")
        self.best_path = None

    # Chạy ACS trong k iterations
    # ------------------------------------------------------------
    def run(self, iterations=1000, patience=100):
        no_improve_rounds = 0
        nodes = list(self.G.G.nodes())

        for it in range(iterations):

            if no_improve_rounds >= patience:
                print(
                    f"Early stopped at iteration {it} "
                    f"(no improvement for {patience} rounds)"
                )
                break

            if len(nodes) < self.n_ants:
                start_nodes = [random.choice(nodes) for _ in range(self.n_ants)]
            else:
                # đặt kiến ngẫu nhiên không trùng city
                start_nodes = random.sample(nodes, self.n_ants)

            ants = []
            for start in start_nodes:
                ant = Ant(
                    graph=self.G,
                    alpha=self.alpha,
                    p=self.p,
                    beta=self.beta,
                    init_node=start,
                    q0=self.q0
                )
                ants.append(ant)

            # xây tour cho mỗi ant
            for ant in ants:
                while ant.has_not_visited:
                    ant.choose_next_node()

                # đóng tour
                last = ant.current_node
                first = ant.init_node
                ant.path.append((last, first))
                ant.total_cost += self.G.get_weight(last, first)

            # chọn iteration-best
            iteration_best_ant = min(ants, key=lambda a: a.total_cost)

            # so với GLOBAL-BEST 
            if iteration_best_ant.total_cost < self.best_cost:
                self.best_cost = iteration_best_ant.total_cost
                self.best_path = iteration_best_ant.path
                best_ant_global = iteration_best_ant
                no_improve_rounds = 0
            else:
                best_ant_global = None
                no_improve_rounds += 1

            # GLOBAL UPDATE CHỈ DÙNG GLOBAL-BEST
            if best_ant_global is not None:
                self.global_update(best_ant_global)

        return self.best_path, self.best_cost

    # GLOBAL UPDATE
    # ------------------------------------------------------------
    def global_update(self, best_ant: Ant):
        L_best = best_ant.total_cost

        if L_best <= EPS:
            return

        for u, v in self.G.G.edges():
            tau = self.G.get_pheromone(u, v)

            is_edge = (u, v) in best_ant.path or (v, u) in best_ant.path

            if is_edge:
                new_tau = (1.0 - self.alpha) * tau + self.alpha * (1.0 / L_best)
            else:
                new_tau = (1.0 - self.alpha) * tau

            self.G.set_pheromone(u, v, new_tau)
