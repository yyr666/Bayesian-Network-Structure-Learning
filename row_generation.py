import numpy as np
from master_problem import MasterProblem
from separation_problem import SeparationProblem

def row_generation(bp, node): # ensure no violation
    n = bp.data.n
    obl_edge = node.obligatory_parent
    forb_edge = node.forbid_parent

    print('Start Row Generation')
    bp.f.write('Start Row Generation\n')
    new_cluster_found = False
    while True:
        print('solve master problem')
        mp = MasterProblem(bp.data,bp.K,bp.C_set,
                            bp.regu_Lambda, bp.save_path_2,
                            None, obl_edge, forb_edge)
        master_model, X, x = mp.solve()
        sol_X = [np.array([var.X for var in var_list]) for var_list in X]
        sol_x = np.array([[x[i, j].X for j in range(n)] for i in range(n)])
        print('solve separation problem')
        sp = SeparationProblem(sol_X, bp.K, bp.C_set)
        have_new_cluster, bp.C_set = sp.solve()
        if not have_new_cluster: # no violation of the constraints
            break
        new_cluster_found = True
    node.sol_X = sol_X
    node.sol_x = sol_x
    # node.val = master_model.objVal # objective for the lastly solved RMLP
    return new_cluster_found

