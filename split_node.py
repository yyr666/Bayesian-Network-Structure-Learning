import time
import copy
from node import Node
import numpy as np

# Solve the edge-forbidden child, then the edge-required child. Each gets its own
# edge restrictions, while families and cuts found in either solve stay in bp.
def split_node(bp, current_node):
    bp.check_time_limit()

    # 1. decide which xij (i<-j) to be branched on -------------------------
    i, j = bp.branching_rule(current_node)
    if (i, j)==(None, None): # all fixed
        return 
    if (j not in current_node.obligatory_parent[i] 
                            and j not in current_node.forbid_parent[i]):

        # 2. forbid i<-j and solve node ------------------------------
        bp.present(f'Solve node for forbidding edge {i}<-{j}')
        obl = copy.deepcopy(current_node.obligatory_parent)
        forb = copy.deepcopy(current_node.forbid_parent)
        desc = copy.deepcopy(current_node.descendants)
        next_node = Node(obl, forb, desc) # copy the node
        next_node.forbid_parent[i].add(j)
        time_solvenode_1 = time.time()
        bp.check_time_limit()
        bp.solve_node(next_node)
        time_solvenode_2 = time.time()
        bp.present(f'Node Solved using {time_solvenode_2-time_solvenode_1} seconds.')
        bp.present('--------------------------')

        # 3. force i<-j and solve node ----------------------------------
        bp.present(f'Solve node for forcing edge {i}<-{j}')
        obl = copy.deepcopy(current_node.obligatory_parent)
        forb = copy.deepcopy(current_node.forbid_parent)
        desc = copy.deepcopy(current_node.descendants)
        next_node = Node(obl, forb, desc) # copy the node
        next_node.obligatory_parent[i].add(j)
        print(next_node.obligatory_parent[i])
        
        # Seed the required-edge child with all compulsory parents so its restricted master can represent that choice.
        basic_pattern = np.zeros(bp.data.n, dtype=int)
        parent_indices = list(next_node.obligatory_parent[i])
        if parent_indices:
            basic_pattern[parent_indices] = 1
        bp.K[i] = np.vstack((bp.K[i], basic_pattern))
        unique_indices = np.unique(bp.K[i],axis=0,return_index=True)[1] # avoid repetition
        bp.K[i] = bp.K[i][np.sort(unique_indices)]
        

        next_node.descendants[j].add(i)
        next_node.set_hierarchy(i, j) # forbid j<-i (or its descendant)
        time_solvenode_1 = time.time()
        bp.check_time_limit()
        bp.solve_node(next_node)
        time_solvenode_2 = time.time()
        bp.present(f'Node Solved using {time_solvenode_2-time_solvenode_1} seconds.')
        bp.present('--------------------------')

