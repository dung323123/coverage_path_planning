import random
from typing import Any, List, Tuple

from ant import Ant


class HACA2:
    """
    Hybrid HACA-ACS cho mục tiêu A:

    1. Nếu có Hamiltonian path/cycle:
        - Chỉ chấp nhận lời giải đi qua đủ N đỉnh (không thiếu).
        - fitness = tổng trọng số (tối ưu TSP).

    2. Nếu đồ thị không có Hamiltonian:
        - Vẫn yêu cầu coverage đủ N đỉnh (cho phép lặp).
        - fitness = tổng trọng số path.

    Chiến lược chuyển luật:
      - acs_mode = False lúc đầu:
          + Ant dùng luật HACA (pheromone-only) để khám phá, ưu tiên coverage.
      - Khi best_path hiện tại là Hamiltonian (đi đủ N node và start == end):
          + acs_mode = True (từ generation sau):
              * Ant dùng luật ACS/TSP (tau^alpha * (1/d)^beta)
              * Đa số path sẽ là Hamiltonian & dần tối ưu cost.

    EFS giữ nguyên:
      - no_improve >= stagnation_m -> enforce_mode = True
      - no_improve >  stagnation_m -> strong evaporation (theta_e)
    """

    def __init__(
        self,
        graph_wrapper,
        population_size: int = 30,
        q: float = 0.8,
        theta_g: float = 0.1,
        theta_l: float = 0.02,
        theta_e: float = 0.6,
        stagnation_m: int = 200,
        max_generations: int = 2000,
        seed: int | None = None,
        acs_alpha: float = 1.0,
        acs_beta: float = 2.0,
    ):
        self.graph_wrapper = graph_wrapper
        self.G = graph_wrapper.G

        self.start = list(self.G.nodes())[0]
        self.population_size = population_size
        self.q = q
        self.theta_g = theta_g
        self.theta_l = theta_l
        self.theta_e = theta_e
        self.stagnation_m = stagnation_m
        self.max_generations = max_generations
        self.acs_alpha = acs_alpha
        self.acs_beta = acs_beta

        self.rng = random.Random(seed)

        self.best_path: List[Any] = []
        self.best_fitness: float = float("inf")

        self.no_improve = 0
        self.last_used_gen = {n: 0 for n in self.G.nodes()}

        # acs_mode = False lúc đầu, sẽ bật khi đã tìm thấy ít nhất 1 Hamiltonian
        self.acs_mode = False

    # =====================================================
    # Local pheromone update
    # =====================================================
    def local_update_edge(self, u, v):
        tau = self.graph_wrapper.get_pheromone(u, v)
        tau0 = self.graph_wrapper.init_pheromone
        new_tau = (1.0 - self.theta_l) * tau + self.theta_l * tau0
        self.graph_wrapper.set_pheromone(u, v, new_tau)

    # =====================================================
    # Utilities
    # =====================================================
    def path_cost(self, path: List[Any]) -> float:
        c = 0.0
        for u, v in zip(path[:-1], path[1:]):
            if self.G.has_edge(u, v):
                c += self.graph_wrapper.get_weight(u, v)
        return c

    def is_hamiltonian(self, path: List[Any]) -> bool:
        if len(path) < 2:
            return False
        nodes = list(self.G.nodes())
        N = len(nodes)
        unique = list(dict.fromkeys(path))
        if len(unique) != N:
            return False
        return path[0] == path[-1]

    # =====================================================
    # FITNESS (MỤC TIÊU A)
    # =====================================================
    def evaluate_path(self, path: List[Any]) -> float:
        if not path:
            return float("inf")

        visited = set(path)
        if len(visited) < len(self.G.nodes()):
            # không cover đủ N đỉnh -> loại
            return float("inf")

        # cover đủ N đỉnh -> minimize tổng trọng số
        return self.path_cost(path)

    # =====================================================
    # Global pheromone update
    # =====================================================
    def global_update(self, use_strong_evap: bool):
        evap = self.theta_e if use_strong_evap else self.theta_g

        # evaporation
        for u, v in self.G.edges():
            tau = self.graph_wrapper.get_pheromone(u, v)
            self.graph_wrapper.set_pheromone(u, v, (1.0 - evap) * tau)

        # deposition trên best_path
        if not self.best_path or self.best_fitness == float("inf"):
            return

        delta = 1.0 / (self.best_fitness + 1e-9)
        for u, v in zip(self.best_path[:-1], self.best_path[1:]):
            if self.G.has_edge(u, v):
                tau = self.graph_wrapper.get_pheromone(u, v)
                self.graph_wrapper.set_pheromone(u, v, tau + self.theta_g * delta)

    # =====================================================
    # MAIN LOOP
    # =====================================================
    def run(self) -> Tuple[List[Any], float]:
        for gen in range(1, self.max_generations + 1):

            enforce_mode = (self.no_improve >= self.stagnation_m)

            ants = [
                Ant(
                    self.graph_wrapper,
                    self.start,
                    self.q,
                    self.rng,
                    self.local_update_edge,
                    acs_alpha=self.acs_alpha,
                    acs_beta=self.acs_beta,
                )
                for _ in range(self.population_size)
            ]

            # Construct solutions
            for ant in ants:
                ant.construct_solution(
                    enforce_mode=enforce_mode,
                    last_used_gen=self.last_used_gen,
                    acs_mode=self.acs_mode,
                )

            # Evaluate
            for ant in ants:
                ant.fitness = self.evaluate_path(ant.path)

            # Best of generation
            gen_best = min(ants, key=lambda a: a.fitness)

            if gen_best.fitness < self.best_fitness:
                self.best_fitness = gen_best.fitness
                self.best_path = gen_best.path[:]
                self.no_improve = 0

                # update recency
                for n in set(self.best_path):
                    self.last_used_gen[n] = gen

                # Nếu best_path là Hamiltonian -> bật acs_mode
                if self.is_hamiltonian(self.best_path):
                    self.acs_mode = True
            else:
                self.no_improve += 1

            # strong evaporation khi stagnation kéo dài
            use_strong_evap = (self.no_improve > self.stagnation_m)
            self.global_update(use_strong_evap)

        return self.best_path, self.best_fitness
