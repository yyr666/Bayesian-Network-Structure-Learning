import numpy as np
import time
from master_problem import MasterProblem
from dca_solver import DCASolver
from Exact_pricing import ExactPricingSolver
# from pricing_IP import pricing_IP
from small_set_search import SmallSetSearchSolver
from local_search import LocalSearchSolver
from gurobipy import GRB

# Both modes can append parent sets to bp.K. The heuristic returns True if a negative
# price triggered another master solve. Exact mode returns one price per child, the LP
# objective, pricing seconds, family weights, edge values, candidate families and LP duals.
# An infeasible restricted master returns None in either mode.
def column_generation(bp, node, exact):

    n = bp.data.n
    obl_edge = node.obligatory_parent
    forb_edge = node.forbid_parent

    bp.present('Start Column Generation')

    new_column_found = False
    maxit = 10
    iterate = 0

    while True: 
        bp.check_time_limit()
        iterate += 1
        
        # 1. Master Problem ------------------------------------------
        print('solve master problem')
        # mp = MasterProblem(bp.data, bp.K, bp.C_set, bp.regu_Lambda, bp.save_path_2,
                        # None, obl_edge, forb_edge)
        mp = MasterProblem(bp, None, node)
        master_model, X, x = mp.solve(time_limit=bp.remaining_time())
        if master_model.Status == GRB.INFEASIBLE:
            bp.present('Master LP is infeasible during column generation.')
            return None
        if master_model.Status == GRB.TIME_LIMIT:
            raise TimeoutError('Master LP reached the time limit during column generation')
        if master_model.Status != GRB.OPTIMAL:
            raise RuntimeError('Master LP did not solve to optimality during column generation')
        master_obj = master_model.ObjVal
        sol_X = [np.array([var.X for var in var_list]) for var_list in X]
        sol_x = np.array([[x[i, j].X for j in range(n)] for i in range(n)])

        # Use the highest-weight column in each convexity row as the candidate supplied to pricing.
        available_choice = {}
        for i in range(n): # set the init value for pricing problem
            available_choice[i] = np.argmax(sol_X[i])
        duals = master_model.getAttr('Pi', master_model.getConstrs())
        pricing_history = []

        # 2. Pricing ----------------------------------------------------------------
        rc_negative = [True]*n
        # 2.1. Exact pricing -----------------------------
        if exact:
            exact_pricing_time = 0
            exact_patterns = []
            for i in range(n):
                bp.check_time_limit()
                init_choice = available_choice[i]
                init_pattern = bp.K[i][init_choice,:] # for warm-start initialization in pricing
                print('exact pricing for node ', i, '--------------------')
                time_1 = time.time()
                
                if bp.method == 'DS':
                    exactsolver = ExactPricingSolver(bp, i, init_pattern, duals, obl_edge, forb_edge)
                    new_pattern, pricing_obj, rc_k_list = exactsolver.solve()

                # else:
                    # minlp_solver = pricing_IP(bp, i, duals, obl_edge, forb_edge)
                    # new_pattern, pricing_obj, _ = minlp_solver.solve_pricing()
                
                # Keep the first occurrence of each column so existing solution indices retain their order.
                unique_indices = np.unique(bp.K[i],axis=0,return_index=True)[1] # avoid repetition
                bp.K[i] = bp.K[i][np.sort(unique_indices)]

                # Report the pool size near the enumeration threshold. The solver reads bp.should_enumerate to select its mode.
                gap_val = bp.UB - bp.LB
                should_enumerate = (bp.node_count >= bp.node_param) and (gap_val <= bp.gap_param)
                # should_enumerate = False # test
                if should_enumerate:
                     bp.present(f"Node {i}: K has {len(bp.K[i])} columns after unique process.")

                # for rc in rc_k_list:
                #     bp.log_reduced_cost(i, rc, 'exact')

                time_2 = time.time()
                exact_pricing_time += time_2 - time_1
                bp.present(f'obj {pricing_obj} ,time {time_2-time_1}')
                bp.present(f'Exact pricing for node {i} , obj {pricing_obj} , time {time_2-time_1}')
                pricing_history.append(pricing_obj)   
                exact_patterns.append(np.array(new_pattern, copy=True))

            # Keep the pricing bounds paired with the LP solution and duals from the same master solve.
            return pricing_history, master_obj, exact_pricing_time, sol_X, sol_x, exact_patterns, duals # directly exit column generation
                
        # 2.2. Heuristic pricing---------------------------------
        
        for i in range(n):
            bp.check_time_limit()

            # 2.2.1. Small set search --------------------------
            print('Search small set for node ', i)
            smallset_solver = SmallSetSearchSolver(bp, i, duals, obl_edge, forb_edge)
            smallset_column_found, smallset_pricing_obj = smallset_solver.solve()
            # if smallset_column_found:
            #     new_column_found = True
            bp.present(f'Small set pricing for node {i} , obj {smallset_pricing_obj}')
            
            # 2.2.2 DCA ------------------------------------
            print('heuristic pricing for node ', i)
            init_choice = available_choice[i]
            init_pattern = bp.K[i][init_choice,:]
            dcasolver = DCASolver(bp, i, init_pattern, duals, obl_edge, forb_edge)
            dcasolver.time_limit = bp.remaining_time()
            bp.K, _, pricing_obj, _ = dcasolver.solve()
            bp.present(f'DCA pricing for node {i} , obj {pricing_obj}')
            # if bp.f:
            #     bp.log_reduced_cost(i, pricing_obj, 'heuristic')
            # print("Pricing Objective ", pricing_obj)
            

            # 2.2.3 Local search----------------------------------
            localsearch_solver = LocalSearchSolver(bp, i, duals, obl_edge, forb_edge)
            local_column_found, local_pricing_obj = localsearch_solver.solve()
            # if local_column_found:
            #     new_column_found = True
            bp.present(f'Local search pricing for node {i} , obj {local_pricing_obj}')

            # All three searches use the same duals. Use the lowest reported price to decide whether to reoptimize the LP.
            pricing_obj = min(smallset_pricing_obj, pricing_obj, local_pricing_obj)
            
            if pricing_obj >= -bp.epsilon2 or iterate >= maxit:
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

