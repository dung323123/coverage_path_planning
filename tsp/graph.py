import math
import networkx as nx


class Graph:
    def __init__(self, graph: nx.Graph, pheromone: float = 0.1):
        """
        Wrapper cho networkx.Graph, giữ thêm thông tin pheromone.
        """
        self.G = graph
        self.init_pheromone = float(pheromone)

        # Gán pheromone ban đầu cho tất cả các cạnh
        for u, v in self.G.edges():
            self.G[u][v]["pheromone"] = float(pheromone)

    def get_weight(self, u, v):
        return self.G[u][v]["weight"]

    def get_pheromone(self, u, v):
        return self.G[u][v]["pheromone"]

    def get_pos(self, u):
        return self.G.nodes[u].get("pos", None)

    def set_pheromone(self, u, v, pheromone: float):
        """
        Cập nhật pheromone với vá NUMERIC:
        - Không cho pheromone âm
        - Nếu NaN/inf thì quay về init_pheromone hoặc giữ giá trị cũ
        => Không thay đổi lý thuyết ACS, chỉ chống lỗi số.
        """
        val = float(pheromone)

        if math.isnan(val):
            # nếu ra NaN thì quay về tau0
            val = self.init_pheromone
        elif math.isinf(val):
            # nếu inf thì giữ lại pheromone cũ để không nổ
            val = self.G[u][v].get("pheromone", self.init_pheromone)

        if val < 0.0:
            val = 0.0

        self.G[u][v]["pheromone"] = val
