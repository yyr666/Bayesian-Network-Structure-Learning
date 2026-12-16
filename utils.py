import numpy as np
import networkx as nx
from collections import deque

def initialize_K(data): # initialize candidate parent sets
    n = data.n
    K = {i: np.zeros((1, n)) for i in range(n)} # One row per candidate family. The first row is the empty parent set.
    return K


def find_cycles(graph, C_set):
    # Rows in graph encode children. Transposing gives NetworkX the source-to-target edge convention.
    G = nx.from_numpy_array(graph.T, create_using=nx.DiGraph)
    print(G)
    try:
        cycle = nx.find_cycle(G)
        cluster = list(dict.fromkeys(edge[0] for edge in cycle))
        C_set.append(cluster)
        print("Find a cycle: ", cluster)
        return cluster, C_set
    except nx.NetworkXNoCycle: # no cycle found
        return None, C_set
    # cycles = list(nx.simple_cycles(G))
    # for cluster in cycles:
    #     cluster = set(cluster)
    #     C_set.append(cluster)
    # # have_cycle = (len(cycles)!=0)
    # return cycles, C_set

# For a symmetric sample-difference matrix, zero entries connect matching samples.
# Return the size of each connected component in first-sample order.
def count_from_difference_matrix(D_S):
    N = D_S.shape[0]
    visited = np.zeros(N, dtype=bool)
    counts = []
    
    for start in range(N):
        if visited[start]:
            continue

        queue = deque([start])
        visited[start] = True
        size = 0

        while queue:
            i = queue.popleft()
            size += 1

            diff_i = D_S[i]              # shape (N,), uint16
            neighbors = (diff_i == 0) & (~visited)
            new_indices = np.nonzero(neighbors)[0]
            for k in new_indices:
                visited[k] = True
                queue.append(k)

        counts.append(size)

    return np.array(counts)