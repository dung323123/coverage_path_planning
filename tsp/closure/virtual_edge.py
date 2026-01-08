import networkx as nx
# Tạo đồ thị thưa nhỏ để test
G = nx.Graph()

# Thêm các node
G.add_nodes_from([0, 1, 2, 3, 4])

# Thêm các cạnh có trọng số và pheromone
edges = [
    (0, 1, 3.0),
    (1, 2, 2.0),
    (2, 3, 4.0),
    (3, 4, 1.5),
    (0, 4, 10.0),   # cạnh rất dài
    # Không có cạnh giữa (0,2), (0,3), (1,3), (1,4), (2,4)
]

# Thêm cạnh vào graph
for u, v, w in edges:
    G.add_edge(u, v, weight=w)  # pheromone khởi tạo = 1.0

import networkx as nx

def metric_closure_region_graph(adj_true) -> nx.Graph:
    G_real = nx.Graph()
    for u, nbrs in adj_true.items():
        for v, w in nbrs.items():
            G_real.add_edge(u, v, weight=w)

    nodes = list(G_real.nodes())
    G_star = nx.Graph()
    G_star.add_nodes_from(nodes)

    for i,u in enumerate(nodes):
        for v in nodes[i+1:]:
            try:
                dist = nx.dijkstra_path_length(G_real, u, v, weight='weight')
            except nx.NetworkXNoPath:
                dist = float('inf')
            G_star.add_edge(u, v, weight=dist)

    return G_star

