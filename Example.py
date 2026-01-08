G = nx.Graph()
edges = [
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 4), (2, 4), (2, 3), (4, 5),
]
G.add_edges_from(edges)
G_nodes = list(G.nodes())  
G_edges = list(G.edges())  
G_degree = dict(G.degree())  
NodeNum = G.number_of_nodes()  
results = calculate_all_centrality_measures(G)
random_seed = 42
nan_same_centrality_matrix = generate_nan_same_centrality_matrix(results, seed=random_seed)
rank_centrality = calculate_rank_matrix(nan_same_centrality_matrix)
print(rank_centrality)

