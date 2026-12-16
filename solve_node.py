import time
import numpy as np
from utils import find_cycles
from master_problem import MasterProblem
from local_search import LocalSearchSolver
import gurobipy as gp
from gurobipy import GRB

# Apply this branch's required and forbidden edges. Record the LP solution in node,
# update the bounds and incumbent in bp, and keep only surviving nodes in bp.node_list.
def solve_node(bp, node): # bp: current branch and price instance
    
    bp.present('Obligatory edges')
    bp.present(node.obligatory_parent)
    bp.present('Forbidden edges')
    bp.present(node.forbid_parent)
    cg_time = 0
    rg_time = 0
    exact_pricing_time = 0
    master_ip_time = 0
    node.completely_solved = False
    node.integer_incomplete_sol = False


    # 1. heuristic CG and RG to add promising columns and needed constraints
    while True:

        bp.check_time_limit()

        # heuristic CG
        cg_time_1 = time.time()
        new_column_found = bp.column_generation(node, exact=False)
        cg_time_2 = time.time()
        cg_time += cg_time_2 - cg_time_1
        
        # RG
        rg_time_1 = time.time()
        new_cluster_found = bp.row_generation(node)
        rg_time_2 = time.time()
        rg_time += rg_time_2 - rg_time_1
        
        if not new_column_found and not new_cluster_found:
            break


    # 2. Do exact pricing once to get a valid LB---------------------------------------
    bp.check_time_limit()
    cg_time_1 = time.time()
    exact_result = bp.column_generation(node, exact=True)
    if exact_result is None:
        raise RuntimeError('Cannot certify node lower bound because the restricted Master LP is infeasible.')
    pricing_objs, master_obj, exact_pricing_time, node.sol_X, node.sol_x, exact_patterns, exact_duals = exact_result
    cg_time_2 = time.time()
    cg_time += cg_time_2 - cg_time_1
    node.completely_solved = all(pricing_obj >= -bp.epsilon2 for pricing_obj in pricing_objs)
    # Each child variable chooses one parent set, so each contributes at most one negative reduced-cost correction.
    # LB = master objective + sum_i min(0, pricing_objs[i]).
    node.val = master_obj + sum(min(0, pricing_obj) for pricing_obj in pricing_objs)
    bp.present(f'The node has Lower Bound {node.val} and master objective {master_obj}')


    for i, pricing_obj in enumerate(pricing_objs):
            
        if pricing_obj >= bp.stop_rc:
            continue

        # Search around this exact-pricing pattern while neighbors retain at least half its reduced-cost improvement.
        stop_rc = min(-bp.epsilon2, 0.5 * pricing_obj)
        localsearch_solver = LocalSearchSolver(
            bp, i, exact_duals, node.obligatory_parent, node.forbid_parent
        )
        added_count, best_added_rc = localsearch_solver.solve_greedy_from_seed(
            exact_patterns[i], stop_rc=stop_rc
        )
        bp.present(
            f'Greedy exact-neighborhood search for node {i} added {added_count} columns, best obj {best_added_rc}'
        )
        
    # 3. Solve Master IP with callback to get valid UB---------------------------------------

    bp.present('Solve Master IP for Upper Bound')
    bp.check_time_limit()
    master_ip_start = time.time()
    # mp_ip = MasterProblem(bp.data, bp.K, bp.C_set, bp.regu_Lambda, bp.save_path_2,
                    # None, node.obligatory_parent, node.forbid_parent, integer=True)
    mp_ip = MasterProblem(bp, None, node, integer=True)
    mp_ip.define_master_problem()

    # At an integer candidate, recover one cycle C and cut every assignment in which
    # all members of C choose an internal parent. The cut also enters the shared cluster list.
    def cycle_callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return

        graph = np.zeros((bp.data.n, bp.data.n))
        for i in range(bp.data.n):
            for j, var in enumerate(model._ip_X[i]):
                if model.cbGetSolution(var) > 0.5:
                    graph[i, :] = model._K[i][j]
                    break

        cycle, bp.C_set = find_cycles(graph, bp.C_set)
        if cycle is None:
            return

        cluster_expr = gp.quicksum(
            model._ip_X[i][k]
            for i in cycle
            for k in range(len(model._K[i]))
            if len([v for v in np.where(model._K[i][k, :] > 0.5)[0] if v in cycle]) != 0
        )
        model.cbLazy(-cluster_expr >= 1 - len(cycle))
        bp.present('Cycle found in IP solution, add lazy cluster cut.')

    mp_ip.model._ip_X = mp_ip.X
    mp_ip.model._K = bp.K
    mp_ip.model.Params.LazyConstraints = 1
    mp_ip.model.Params.TimeLimit = bp.remaining_time()
 
    time_1 = time.time()
    ip_model, ip_X, ip_x = mp_ip.solve(callback=cycle_callback)
    time_2 = time.time()
    ip_time = time_2 - time_1
    bp.present(f'Solve IP time {ip_time}')

    if ip_model.SolCount > 0 and ip_model.Status != GRB.INFEASIBLE:
        obj_val = ip_model.ObjVal
        incumbent_sol = [np.array([var.X for var in var_list]) for var_list in ip_X]
        if bp.is_valid_integer_solution(incumbent_sol) and bp.update_ub(obj_val, incumbent_sol):
            bp.present(f'Update UB from Master IP to {bp.UB}')
        elif not bp.is_valid_integer_solution(incumbent_sol):
            bp.present('Master IP incumbent was not accepted as UB because it is not a certified DAG.')
            
    if ip_model.Status == GRB.INFEASIBLE:
        bp.present('Restricted Master IP is infeasible; continue because this is not a valid node infeasibility proof.')
        # The current implementation drops this node even though infeasibility only concerns the current column pool.
        if node in bp.node_list:
            bp.node_list.remove(node)
        del node
        return
    elif ip_model.Status == GRB.TIME_LIMIT:
        bp.check_time_limit()

    master_ip_end = time.time()
    master_ip_time = master_ip_end - master_ip_start

    
    
        
    # 4. Deal with node, prune it or add to list ------------------------------
    if bp.should_enumerate:
        bp.present('Enumeration trigger reached; continue with certified bound logic.')

    if node.val >= bp.UB - bp.epsilon: # prune by bound
        bp.present('Node is pruned.')
        if node in bp.node_list: # case of continue solving
            bp.node_list.remove(node)
        del node # prune this node

    elif node.completely_solved:
        bp.present('Node is exactly solved.')
        integer_solution = bp.is_integral_solution(node.sol_X)

        # prune by integrality
        if integer_solution: # already node.val < UB
            if bp.is_valid_integer_solution(node.sol_X):
                bp.update_ub(master_obj, node.sol_X)
                bp.present(f'Update UB to {bp.UB}')
                if node in bp.node_list: # case of continue solving
                    bp.node_list.remove(node)
                del node
            else:
                raise RuntimeError('Exact node solution is integral but not acyclic; row generation failed to certify the node.')

        # An LP with fractional family weights still needs branching after pricing has converged.
        else: # a fractional solution
            node.integer_incomplete_sol = False
            if node not in bp.node_list:
                bp.node_list.append(node)
            bp.present('Node is added to the splitting list.')
            bp.present(f'Currently Node List has {len(bp.node_list)} elements.')

    # node incompletely solved    
    else:
        integer_solution = bp.is_integral_solution(node.sol_X)
        if integer_solution: # integer incomplete solution
            node.integer_incomplete_sol = True
            if bp.is_valid_integer_solution(node.sol_X) and bp.update_ub(master_obj, node.sol_X):
                bp.present('Update UB by incomplete integer solution.')
            elif not bp.is_valid_integer_solution(node.sol_X):
                bp.present('Incomplete integer solution was not accepted as UB because it is not a certified DAG.')
            bp.present('The node has incompletely solved int sol')
        else:
            node.integer_incomplete_sol = False

        bp.present('Node is inexactly solved.')
        if node not in bp.node_list:
            bp.node_list.append(node)
            bp.present('Node is added to the splitting list.')
    
    bp.node_count += 1
    bp.present(f'Have solved {bp.node_count} nodes.')
    bp.present(f'Currently Node List has {len(bp.node_list)} elements.')
    bp.present(f'Total Column Generation Time: {cg_time}')
    bp.present(f'Total Row Generation Time: {rg_time}')
    bp.present(f'Total Exact Pricing Time: {exact_pricing_time}')
    bp.present(f'Total Master IP Time: {master_ip_time}')

    # bp.log_bounds()

