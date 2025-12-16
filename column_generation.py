import numpy as np
import time
from master_problem import MasterProblem
from dca_solver import DCASolver
from Exact_pricing import ExactPricingSolver

def column_generation(bp, node, exact):
    """
    Perform Column Generation (Pricing) to add new promising patterns to the Master Problem.
    
    The function iteratively solves the Master Problem to get dual variables,
    then solves the Pricing Problem (subproblem) for each node to find a new parent set pattern
    with negative reduced cost.
    
    Args:
        bp (Branch_and_Price): The main Branch and Price instance.
        node (Node): The current search tree node.
        exact (bool): If True, use exact pricing (MIP solver). If False, use heuristic pricing (DCA).

    Returns:
        If exact=True: returns (pricing_history, master_obj, exact_pricing_time)
        If exact=False: returns new_column_found (bool)
    """
    n = bp.data.n
    obl_edge = node.obligatory_parent
    forb_edge = node.forbid_parent

    print('Start Column Generation')
    bp.f.write('Start Column Generation\n')

    new_column_found = False # in the whole CG process, whether find a new column
    
    while True:
        rc_negative = [True]*n 
        # iteratively solve master and pricing problem
        
        # Master Problem----------------------------
        print('solve master problem')
        mp = MasterProblem(bp.data, bp.K, bp.C_set, bp.regu_Lambda, bp.save_path_2,
                        None, obl_edge, forb_edge)
        master_model, X, x = mp.solve()
        master_obj = master_model.ObjVal
        sol_X = [np.array([var.X for var in var_list]) for var_list in X]
        available_choice = {} # patterns with positive LP sol
        # set the init value for pricing problem
        for i in range(n):
            available_choice[i] = np.argmax(sol_X[i])
        duals = master_model.getAttr('Pi', master_model.getConstrs())
        pricing_history = []

        # exact pricing, just one iteration------------------------
        if exact:
            exact_pricing_time = 0
            for i in range(n):
                if not rc_negative:
                    continue # only solve for rc<0 node
                l = 0
                if i in obl_edge.keys():
                    l += len(obl_edge[i])
                if i in forb_edge.keys():
                    l += len(forb_edge[i])
                if l==n: # have fixed all edges, skip this node
                    rc_negative[i] = False
                    continue 
                init_choice = available_choice[i]
                init_pattern = bp.K[i][init_choice,:] # for warm-start initialization in DCA
                print('exact pricing for node ', i, '--------------------')
                time_1 = time.time()
                exactsolver = ExactPricingSolver(bp.data, bp.K, i,
                                                    init_pattern, duals, bp.C_set,
                                                    1e-3, bp.regu_Lambda,
                                                    obl_edge, forb_edge,
                                                    bp.save_path_2)
                bp.K, _, pricing_obj = exactsolver.solve()
                time_2 = time.time()
                exact_pricing_time += time_2 - time_1
                print('obj ', pricing_obj, ' ,time ', time_2-time_1)
                bp.f.write("Exact pricing for node "+str(i)+' , obj '+str(pricing_obj)+
                                ' , time '+ str(time_2-time_1)+'\n')
                pricing_history.append(pricing_obj)   
            # print(pricing_history)
            # print(master_obj)
            # print(sum(pricing_history)+master_obj, bp.UB)
            # print('****************')
            # node.val = sum(pricing_history)+master_obj
            return pricing_history, master_obj, exact_pricing_time # directly exit column generation
                
        # Heuristic pricing---------------------------------------
        for i in range(n):
            # check whether parent of node i is all fixed
            l = 0
            if i in obl_edge.keys():
                l += len(obl_edge[i])
            if i in forb_edge.keys():
                l += len(forb_edge[i])
            if l==n: # have fixed all edges, skip this node
                rc_negative[i] = False
                continue 
            
            init_choice = available_choice[i]
            init_pattern = bp.K[i][init_choice,:] # for warm-start initialization in DCA

            print('heuristic pricing for node ', i)
            dcasolver = DCASolver(bp.data, 
                            bp.K, i, init_pattern, duals, bp.C_set, 1e5, 1e5, 1e-6, 1e-4, bp.regu_Lambda, 
                            obl_edge, forb_edge)
            bp.K, _, pricing_obj, _ = dcasolver.solve()
            bp.f.write("Heuristic pricing for node "+str(i)+' , obj '+str(pricing_obj)+'\n')
            print("Pricing Objective ", pricing_obj)
            if pricing_obj >= -bp.epsilon:
                rc_negative[i] = False # any node has negative reduced cost
            
            # ensure no repeat patterns, while preserve the order
            unique_indices = np.unique(bp.K[i],axis=0,return_index=True)[1] # avoid repetition
            bp.K[i] = bp.K[i][np.sort(unique_indices)]
            pricing_history.append(pricing_obj)
            
        if sum(rc_negative)<bp.epsilon: # all nodes have nonnegative rc
            print('\n')
            break
        new_column_found = True # not end in one iteration
    return new_column_found

