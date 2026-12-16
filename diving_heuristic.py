import numpy as np
import time
from gurobipy import GRB
from master_problem import MasterProblem
from dca_solver import DCASolver
from separation_problem import SeparationProblem
# from utils import initialize_K
from node import Node


# Build a starting incumbent before processing the root. Family fixings live only
# in the dive, while the columns and cluster cuts it finds are available at the root.
class DivingHeuristic:
    def __init__(self, bp):
        self.bp = bp
        self.data = bp.data
        self.regu_Lambda = bp.regu_Lambda
        self.method = bp.method
        # self.K = None # represent the set of candidate parent sets
        # self.C_set = [] # cluster set
        self.save_path_1 = bp.save_path_1 # for saving algorithm outputs
        # self.save_path_2 = save_path + '_diving_GurobiLog.txt' # for saving Gurobi outputs
        self.evaluation_time = 0
        self.separation_time = 0
        self.pricing_time = 0
        

    # After the last fixing, separate again on the fully fixed master before accepting its objective.
    def certify_fixed_solution(self, node_fixed, diving_node):
        while True:
            self.bp.check_time_limit()
            mp = MasterProblem(self.bp, node_fixed, diving_node)
            master_model, X, x = mp.solve()
            if master_model.Status == GRB.INFEASIBLE:
                return None, None
            if master_model.Status != GRB.OPTIMAL:
                raise RuntimeError('Diving master problem did not solve to optimality')

            sol_X = [np.array([var.X for var in var_list]) for var_list in X]
            sp = SeparationProblem(sol_X, self.bp.K, self.bp.C_set)
            have_new_cluster, self.bp.C_set = sp.solve()
            if not have_new_cluster:
                return master_model.ObjVal, sol_X


    # Return the fixed master's objective and family weights, or (None, None) if a fixing makes it infeasible.
    def diving_heuristic_solve(self): # once fix an x_iJ for one i
        
        d = self.data
        n = d.n
        ndata = d.ndata
        regu_Lambda = self.regu_Lambda
        self.LP_obj_history = []
        pricing_err = 1e-3 # for determining negative reduced cost
        # clean the log file
        # with open(self.save_path_2, 'w') as f2:
            # pass

        node_fixed = {} # {i: [0,1,0,0]} means choosing the second pattern for i
        fixed_length = 0 # how many nodes have fixed
        diving_node = Node({}, {}, {})
        for i in range(self.data.n):
            diving_node.obligatory_parent[i] = set()
            diving_node.forbid_parent[i] = set()
            diving_node.descendants[i] = set()
        for i in range(self.data.n):
            diving_node.forbid_parent[i].add(i)
        '''
        Start diving heuristic procedure
        '''
        while fixed_length < n: # solution not complete 
            rc_negative = [True] * n # to determine whether exit pricing loop
            for i in node_fixed.keys():
                rc_negative[i] = False # no pricing for fixed nodes
            pricing_history = dict() # to record pricing objective values
            
            pricing_part_time_start = time.time()
            '''
            Start Column Generation
            '''
            while True:
                # solve master problem
                mp = MasterProblem(self.bp, node_fixed, diving_node)
                master_model, X, x = mp.solve()
                if master_model.Status == GRB.INFEASIBLE:
                    return None, None
                if master_model.Status != GRB.OPTIMAL:
                    raise RuntimeError('Diving master problem did not solve to optimality')
                sol_X = [np.array([var.X for var in var_list]) for var_list in X]

                available_choice = {} # choice of patterns for initialization in DCA
                for i in range(n):
                    available_choice[i] = np.argmax(sol_X[i])
                duals = master_model.getAttr('Pi', master_model.getConstrs())

                # solve pricing problem
                for i in range(n):
                    if rc_negative[i]: # negative reduced cost
                        print('Solve pricing for node ', i)
                        init_choice = available_choice[i]
                        init_pattern = self.bp.K[i][init_choice,:] # DCASolver currently starts from a random vector.

                        dcasolver = DCASolver(self.bp, i, init_pattern, duals,
                                                diving_node.obligatory_parent, diving_node.forbid_parent)
                        self.bp.K, pattern, pricing_obj, eval_time = dcasolver.solve()
                        
                        self.evaluation_time += eval_time # total evaluation time in Lovasz extension functions
                        
                        unique_indices = np.unique(self.bp.K[i],axis=0,return_index=True)[1] # avoid repetition
                        self.bp.K[i] = self.bp.K[i][np.sort(unique_indices)]
                        rc_negative[i] = pricing_obj < -pricing_err
                        pricing_history[i] = round(pricing_obj,2)

                if sum(rc_negative) <= pricing_err: # all reduced cost nonnegative
                    break

                print('Pricing objective\n', pricing_history.values())
                print('------------------------------------')
            pricing_part_time_end = time.time()
            self.pricing_time += pricing_part_time_end - pricing_part_time_start
            print('Pricing objective\n', pricing_history.values())

            '''
            Start Row Generation
            '''
            separation_part_start_time = time.time()
            print('***********begin separation***********')
            while True:
                
                mp = MasterProblem(self.bp, node_fixed, diving_node)
                master_model, X, x = mp.solve()
                if master_model.Status == GRB.INFEASIBLE:
                    return None, None
                if master_model.Status != GRB.OPTIMAL:
                    raise RuntimeError('Diving master problem did not solve to optimality')
                sol_X = [np.array([var.X for var in var_list]) for var_list in X]
                
                sp = SeparationProblem(sol_X, self.bp.K, self.bp.C_set)
                have_new_cluster, self.bp.C_set = sp.solve()
                if not have_new_cluster: # no violation of the constraints
                    break
            separation_part_end_time = time.time()
            self.separation_time += separation_part_end_time - separation_part_start_time
            obj = master_model.objVal # objective for the lastly solved RMLP
            self.LP_obj_history.append(round(obj, 2))

            # Choose the largest positive family weight among unfixed variables and commit that variable to its parent set.
            best_val = 0
            for i in range(len(sol_X)):
                    if i not in node_fixed.keys(): # only for unfixed node
                        v = sol_X[i] # vector of fractional numbers
                        for k in np.where(v>0)[0]:
                            if v[k] > best_val:
                                best_val = v[k]
                                best_index = (i, k)
            (i, k) = best_index
            v = sol_X[i]
            v[k] = 1
            # set other x solutions to 0 for node i
            for k_ in np.where(v>0)[0]:
                if k_ != k:
                    v[k_] = 0
            node_fixed[i] = v

            best_pattern = self.bp.K[i][k]
            for j in range(len(best_pattern)):
                if best_pattern[j] > 0.5:
                    diving_node.obligatory_parent[i].add(j)
                    diving_node.set_hierarchy(i, j)
                    # print('set hierarchy for ', i, '<-', j)

            fixed_length = len(node_fixed.keys())
            if fixed_length==n:
                break

        return self.certify_fixed_solution(node_fixed, diving_node)
        
        
    
    def print_result(self):
        d = self.data
        n = d.n
        self.bp.present('Number of Patterns for each node')
        pattern_counts = ' '.join(str(len(self.bp.K[i])) for i in range(n))
        self.bp.present(pattern_counts)
        self.bp.present(f'Number of clusters: {len(self.bp.C_set)}')
        self.bp.present(f'Graph:\n{self.graph}')
        self.bp.present(f'LP objective history:\n{self.LP_obj_history}')
        # self.bp.present(f'IP objective history:\n{self.IP_obj_history}')
        self.bp.present(f'BIC score: {round(self.BIC_score, 2)}')
        self.bp.present(f'Evaluation time in DCA: {round(self.evaluation_time, 2)}')
        self.bp.present(f'Pricing time: {round(self.pricing_time, 2)}')
        self.bp.present(f'Separation time: {round(self.separation_time, 2)}')
        self.bp.present(f'Find cycle time: {round(self.findcycle_time, 2)}')
        return self.bp.f
        
