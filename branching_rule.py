import copy
from master_problem import MasterProblem

def branching_rule(bp, node):
    """
    Apply strong branching rule to select the best variable (edge) to branch on.
    
    The function evaluates potential branching candidates (fractional edges).
    For each candidate edge (i, j), it tentatively fixes the edge (i <- j) and forbids it,
    solving the root node relaxation for both cases to estimate the increase in lower bound (pseudocost).
    The branching variable maximizing the product of the lower bound increases is chosen.

    Args:
        bp (Branch_and_Price): The main Branch and Price instance.
        node (Node): The current node in the search tree.

    Returns:
        tuple: (best_i, best_j) representing the edge j -> i to branch on.
    """
    print('=======Start Strong Branching=========')
    bp.f.write('=======Start Strong Branching=========\n')
    # decision to fix best_i <- best_j
    best_i = None
    best_j = None
    print(node.sol_x)
    best_score = -1 # initialize as negative
    for i in range(bp.data.n):
        for j in range(bp.data.n):
            sol_x = node.sol_x[i, j]
            if abs(round(sol_x)-sol_x)<bp.epsilon: # integer
                continue # only consider fractional xij
            if (j not in node.obligatory_parent[i]
                and j not in node.forbid_parent[i]):
                # forbid i <- j
                obl_edge = node.obligatory_parent
                forb_edge = copy.deepcopy(node.forbid_parent)
                forb_edge[i].add(j)
                mp = MasterProblem(bp.data, bp.K, bp.C_set, bp.regu_Lambda, bp.save_path_2,
                            None, obl_edge, forb_edge)
                master_model, X, x = mp.solve()
                # if master_model.Status==2: # optimal
                delta_1 = max(node.val - master_model.objVal, 0)
                # fix i <- j
                obl_edge = copy.deepcopy(node.obligatory_parent)
                obl_edge[i].add(j)
                forb_edge = node.forbid_parent
                mp = MasterProblem(bp.data, bp.K, bp.C_set, bp.regu_Lambda, bp.save_path_2,
                                None, obl_edge, forb_edge)
                master_model, X, x = mp.solve()
                    # if master_model.Status==2: # optimal
                delta_2 = max(node.val - master_model.objVal, 0)
                if delta_1 * delta_2 >= best_score:
                    best_score = delta_1 * delta_2
                    best_i = i
                    best_j = j
    print('Strong branching found (i, j): ', best_i, best_j)
    bp.f.write('Strong branching found (i, j): '+str(best_i)+'<-'+str(best_j)+'\n')
    print('================================')
    bp.f.write('=============================\n')
    return best_i, best_j

