import continuous_scores
import discrete_scores
import numpy as np
from data import Data
import math

def gobnilp_file_to_mtx(file_content, init_index):
    lines = file_content.split('\n')
    edges = []
    nodes = set()
    for line in lines:
        if '<-' in line:
            child_part, parents_part = line.split('<-')
            child = int(child_part.strip())- init_index    
            parents = []
            if len(parents_part.split())>=2:
                parents_str = parents_part.split()[0]
                parents = [int(p.strip())-init_index for p in parents_str.split(',')]
            else:
                parents = []
            edges.append((child, parents))
            nodes.add(child)
            nodes.update(parents)
    num_nodes = max(nodes) + 1
    adjacency_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
    for child, parents in edges:
        for parent in parents:
            adjacency_matrix[parent][child] = 1
    return adjacency_matrix

gobnilp_file_path = "D:\\Research\\Bayesian Network Research\\code\\Experiment History\\3.24\\gobnilp_15_0.27_0.txt"
with open(gobnilp_file_path) as file:
        gobnilp_content = file.read()
graph = gobnilp_file_to_mtx(gobnilp_content,0).T

# file_path = 'D:\\Research\\Bayesian Network Research\\data\\ALARM\\alarm.txt'
# data = Data(data_type='D')
# data.load_data(file_path)
# n = data.n
# ndata = data.ndata
# regu_Lambda = 0.5 * np.log(ndata)
# print(data.arity)

# total_cost = 0
# for i in range(n):
#     parent_pattern = graph[i,:]
#     J = np.where(parent_pattern>0.5)[0].tolist()
#     cost = discrete_scores.cost
#     cost_value = cost(data, J, i)
#     local_cost_obj = (cost_value * ndata) + regu_Lambda*(data.arity[i]-1)*math.prod([data.arity[j] for j in J])
#     local_score = -local_cost_obj#- np.log(ndata)
#     total_cost += local_score
#     print(i, ' ',local_score)
# print(total_cost)

# graph = np.zeros((15,15))
# graph[0, [14, 6, 8]] = 1
# graph[8, [9]] = 1
# graph[10, [1,11,13]] = 1
# graph[13, [0,14,8]] = 1
# graph[11, [1,13,7]] = 1
# graph[7, [4, 6, 8]] = 1
# graph[12, [0,6]] = 1
# graph[2, [9]] = 1
# graph[3, [2,4,6]] = 1
# graph[5, [10]] = 1

file_path = 'D:\\Research\\Bayesian Network Research\\data\\Generate DAGs\\Data_15_0.27_0.txt'
data = Data(data_type='C')
data.load_data(file_path)
n = data.n
ndata = data.ndata
regu_Lambda = 0.5 * np.log(data.ndata)

total_cost =0
for i in range(n):
    parent_pattern = graph[i,:]
    J = np.where(parent_pattern>0.5)[0].tolist()
    cost = continuous_scores.cost
    local_cost_obj = np.log(cost(data, J, i)) * ndata / 2 + (1 + np.log(2 * np.pi)) * ndata / 2 + regu_Lambda * len(J)
    local_score = -local_cost_obj- np.log(ndata)
    print(i, ' ',local_score)
    total_cost += local_score
print(total_cost)