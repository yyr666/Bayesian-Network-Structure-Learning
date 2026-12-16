import numpy as np
from master_problem import MasterProblem
from separation_problem import SeparationProblem
from gurobipy import GRB

# Re-solve the node LP after each new cluster cut. Return whether bp.C_set grew,
# or None if the restricted LP is infeasible.
def row_generation(bp, node): # ensure no violation
    n = bp.data.n
    obl_edge = node.obligatory_parent
    forb_edge = node.forbid_parent

    bp.present('Start Row Generation')
    new_cluster_found = False
    while True:
        bp.check_time_limit()

        # 1. Master problem--------------------------------
        print('solve master problem')
        # mp = MasterProblem(bp.data,bp.K,bp.C_set,
                            # bp.regu_Lambda, bp.save_path_2,
                            # None, obl_edge, forb_edge)
        mp = MasterProblem(bp, None, node)
        master_model, X, x = mp.solve(time_limit=bp.remaining_time())
        if master_model.Status == GRB.INFEASIBLE:
            bp.present('Master LP is infeasible during row generation.')
            return None
        sol_X = [np.array([var.X for var in var_list]) for var_list in X]
        sol_x = np.array([[x[i, j].X for j in range(n)] for i in range(n)])
        print(f'master objective: {master_model.objVal}')
        print('solve separation problem')

        # 2. Separation problem-------------------------------------
        sp = SeparationProblem(sol_X, bp.K, bp.C_set)
        have_new_cluster, bp.C_set = sp.solve(time_limit=bp.remaining_time())
        if not have_new_cluster: # no violation of the constraints
            break
        new_cluster_found = True
    # Store weights and implied edge values from the last LP once separation returns no new cluster.
    node.sol_X = sol_X
    node.sol_x = sol_x
    # node.val = master_model.objVal # objective for the lastly solved RMLP
    return new_cluster_found

