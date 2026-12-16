import time
import numpy as np
from diving_heuristic import DivingHeuristic
from utils import initialize_K
from node import Node
from column_generation import column_generation
from row_generation import row_generation
from branching_rule import branching_rule
from split_node import split_node
from solve_node import solve_node
from warm_start import apply_gobnilp_gi_warm_start


# One instance owns the search tree for one data set. All search nodes share K
# and C_set. K[i][k, j] = 1 means j is a parent of i in candidate family k.
class Branch_and_Price:
    def __init__(self, data, regu_Lambda, method, time_limit, save_path, tuning_params=None):
        
        self.data = data
        self.data_type = data.data_type
        self.regu_Lambda = regu_Lambda
        self.method = method
        self.time_limit = time_limit

        tuning_params = tuning_params or {}

        self.K = None # represent the set of candidate parent sets (patterns)
        self.C_set = [] # set of clusters for acyclicity constraints
        self.should_enumerate = False
        self.epsilon = 1e-6 # tolerance for floating point comparisons
        self.epsilon2 = 1e-4
        self.maxit = 1e5
        self.gap_param = 100 # condition for enumeration
        self.node_param = int(tuning_params.get('node_param', 10)) # condition for enumeration
        self.heuristic_pricing_time_limit = float(tuning_params.get('heuristic_pricing_time_limit', 30))
        self.lb_certification_time_limit = float(tuning_params.get('lb_certification_time_limit', 60))
        self.small_parent_set = int(tuning_params.get('small_parent_set', 3))
        # self.add_limit = int(tuning_params.get('add_limit', 10))
        self.stop_rc = float(tuning_params.get('stop_rc', -10.0))
        self.node_list = [] # List of open nodes in the B&B tree
        self.node_count = 0 # Counter for number of nodes processed
        self.pricing_count = 0 # Counter for pricing iterations (x-axis for plots)

        self.save_path_1 = save_path + '_results.txt' # for saving algorithm outputs
        self.save_path_2 = save_path + '_Exact_Pricing_Log.txt' # for saving Gurobi outputs
        # self.save_path_3 = save_path + '_Plot_Log.csv'
        self.f = None # File handler for logging
        # self.f_log = None # File handler for reduced cost logging

        self.evaluation_time = 0
        self.separation_time = 0
        self.column_generation_time = 0
        self.UB = float('inf') # Upper Bound (from integer solution)
        self.LB = -float('inf') # Lower Bound (from relaxed solution)
        self.root_optimality_gap = None
        self.final_optimality_gap = None
        self.incumbent_sol = None # best integer solution found so far
        self.incumbent_K = None # column snapshot matching incumbent_sol
        self.time_find_sol = None # elapsed time when UB is last improved
        self._last_solved_node = None # most recent node passed into solve_node
        
        
        

    # These methods pass the shared search state to the per-node algorithms.
    
    def column_generation(self, node, exact):
        return column_generation(self, node, exact)


    def row_generation(self, node): # ensure no violation
        return row_generation(self, node)
    

    def branching_rule(self, node):
        return branching_rule(self, node)
    

    def solve_node(self, node): # self: current branch and price instance
        self._last_solved_node = node
        return solve_node(self, node)
        

    def split_node(self, current_node):
        return split_node(self, current_node)

# functions log bounds -----------------------------------------------

    # def log_bounds(self):
    #     current_time = time.time()
    #     elapsed = current_time - self.start_time if hasattr(self, 'start_time') else 0
    #     self.f_log.write(f"LOG_BOUNDS,{elapsed},{self.node_count},{self.LB},{self.UB},{len(self.node_list)}\n")
    #     self.f_log.flush()

    # def log_reduced_cost(self, node_idx, rc, source_type):
    #     self.f_log.write(f"LOG_RC,{node_idx},{self.node_count},{rc},{source_type}\n")
    #     self.f_log.flush()

# functions for update and record status-----------------------------------------

    def remaining_time(self):
        return max(0, self.deadline - time.time())

    def check_time_limit(self):
        remain = self.remaining_time()
        if remain > 0:
            return
        raise TimeoutError
        

    def present(self, msg):
        print(msg)
        self.f.write(str(msg) + '\n')

    # For a near-zero LB, return zero when the bounds agree within epsilon and infinity otherwise.
    def compute_optimality_gap(self):
        if self.LB == -float('inf') or self.UB == float('inf'):
            return float('inf')
        if abs(self.LB) <= self.epsilon:
            return 0.0 if abs(self.UB - self.LB) <= self.epsilon else float('inf')
        return (self.UB - self.LB) / abs(self.LB)

    def refresh_global_lb(self):
        # An open node without a pricing bound leaves the global lower bound unknown.
        if any(node.val is None for node in self.node_list):
            self.LB = -float('inf')
            self.present(f'Update LB to {self.LB}')
            return self.LB

        # The smallest open-node bound covers the remaining search. An empty queue closes the gap to a finite UB.
        node_bounds = [node.val for node in self.node_list]
        if node_bounds:
            self.LB = max(self.LB, min(node_bounds))
        elif self.UB < float('inf'):
            self.LB = self.UB
        self.present(f'Update LB to {self.LB}')
        return self.LB

    # An interrupted solve can leave the active node outside the queue. Include it when recovering missing bounds.
    def certify_missing_lb(self):
        if self.LB != -float('inf'):
            return

        nodes = list(self.node_list)
        if self._last_solved_node is not None and self._last_solved_node not in nodes:
            nodes.append(self._last_solved_node)
        nodes = [node for node in nodes if node.val is None]
        if not nodes:
            self.refresh_global_lb()
            return

        self.present('LB is -inf; run exact pricing to certify missing node lower bounds.')
        original_deadline = self.deadline
        original_should_enumerate = self.should_enumerate
        # Allow a separate certification window when the search deadline expires before a bound is available.
        certify_deadline = time.time() + self.lb_certification_time_limit
        if self.deadline < certify_deadline:
            self.deadline = certify_deadline
        self.should_enumerate = False

        try:
            for node in nodes:
                try:
                    exact_result = self.column_generation(node, exact=True)
                except TimeoutError:
                    self.present('Exact pricing fallback reached its certification time limit.')
                    break

                if exact_result is None:
                    self.present('Cannot certify a node lower bound because the restricted Master LP is infeasible.')
                    continue

                pricing_objs, master_obj, _, node.sol_X, node.sol_x, _, _ = exact_result
                node.completely_solved = all(pricing_obj >= -self.epsilon2 for pricing_obj in pricing_objs)
                node.val = master_obj + sum(min(0, pricing_obj) for pricing_obj in pricing_objs)
                self.present(f'Certified node lower bound {node.val} with master objective {master_obj}')

                if node.val >= self.UB - self.epsilon:
                    if node in self.node_list:
                        self.node_list.remove(node)
                elif node not in self.node_list:
                    self.node_list.append(node)
        finally:
            self.should_enumerate = original_should_enumerate
            self.deadline = original_deadline

        self.refresh_global_lb()

    def is_integral_solution(self, sol_X):
        if sol_X is None or len(sol_X) != self.data.n:
            return False
        for sol in sol_X:
            round_sol = np.round(sol)
            if (abs(sol - round_sol) > self.epsilon).any():
                return False
            # if abs(np.sum(round_sol) - 1) > self.epsilon:
            #     return False
        return True

    def solution_graph(self, sol_X):
        if not self.is_integral_solution(sol_X):
            return None
        graph = np.zeros((self.data.n, self.data.n))
        for i, sol in enumerate(sol_X):
            choice = int(np.argmax(sol))
            if choice >= len(self.K[i]):
                return None
            graph[i, :] = self.K[i][choice, :]
        return graph

    def is_acyclic_graph(self, graph):
        if graph is None:
            return False
        if (np.diag(graph) > self.epsilon).any():
            return False

        # Remove parentless vertices in topological order. If vertices remain, their edges contain a directed cycle.
        indegree = np.sum(graph > 0.5, axis=1).astype(int)
        stack = [i for i in range(self.data.n) if indegree[i] == 0]
        visited = 0
        while stack:
            parent = stack.pop()
            visited += 1
            for child in np.where(graph[:, parent] > 0.5)[0]:
                indegree[child] -= 1
                if indegree[child] == 0: 
                    stack.append(child)
        return visited == self.data.n

    def is_valid_integer_solution(self, sol_X):
        return self.is_acyclic_graph(self.solution_graph(sol_X))

    def update_ub(self, new_ub, incumbent_sol=None):
        if new_ub >= self.UB - self.epsilon:
            return False
        self.UB = new_ub
        if incumbent_sol is None:
            self.incumbent_sol = None
            self.incumbent_K = None
        else:
            self.incumbent_sol = [np.array(sol, copy=True) for sol in incumbent_sol]
            # Keep the columns that these indices select, since later pricing can grow the shared pool.
            self.incumbent_K = {
                i: np.array(self.K[i][:len(self.incumbent_sol[i])], copy=True)
                for i in range(self.data.n)
            }
        self.time_find_sol = time.time() - self.start_time
        return True

    def incumbent_column_set(self):
        return self.incumbent_K if self.incumbent_K is not None else self.K

# main function: solve branch-price-and-cut-----------------------------------------

    # Return the incumbent family weights, UB, matching K, open log, completion flag,
    # node count, root gap, final gap and elapsed time of the last incumbent improvement.
    # The experiment runner appends the graph and score to the log, then closes it.
    def solve(self):
        
        self.f = open(self.save_path_1, 'w')
        # self.f_log = open(self.save_path_3, 'w')
        
        self.start_time = time.time()
        self.deadline = self.start_time + self.time_limit
        timed_out = False

        self.K = initialize_K(self.data)

        # 1. Initialize with Diving Heuristic to get initial UB--------------
        dh = DivingHeuristic(self)
        diving_start = time.time()

        ub_by_diving, incumbent_by_diving = dh.diving_heuristic_solve()
        if ub_by_diving is not None and self.is_valid_integer_solution(incumbent_by_diving):
            self.update_ub(ub_by_diving, incumbent_by_diving)
        else:
            self.present('Diving heuristic did not return a certified acyclic integer incumbent.')
        diving_end = time.time()
        self.present(f'Total time for diving: {round(diving_end-diving_start, 2)}')
        self.present(f'Upper bound by diving: {self.UB}')
        # self.log_bounds() # Log initial state
        
        apply_gobnilp_gi_warm_start(self)

        # 2. Create root node------------------------------------------------
        try:

            time1 = time.time()
            root_node = Node({}, {}, {})
            for i in range(self.data.n):
                root_node.obligatory_parent[i] = set()
                root_node.forbid_parent[i] = set()
                root_node.descendants[i] = set()
            for i in range(self.data.n):
                root_node.forbid_parent[i].add(i)
            self.solve_node(root_node)
            self.refresh_global_lb()
            self.root_optimality_gap = self.compute_optimality_gap()
            self.present(f'Get an LB: {self.LB}')
            self.present(f'Root optimality gap: {self.root_optimality_gap}')
            time2 = time.time()
            self.present(f'Solve root node use {time2-time1} seconds.')

        # 3. Iterate through nodes using Best Bound Search strategy------------
            while self.node_list and (self.UB-self.LB)>self.epsilon2:
                self.check_time_limit()
                # best bound search
                # self.refresh_global_lb()
                best_LB = float('inf')
                for node in self.node_list:
                    if node.val < best_LB:
                        best_node = node
                        best_LB = node.val
                self.present('-------------------------------')
                self.present(f'Select node with LP bound {best_LB}')

                # self.LB = best_LB # global LB is the minimum bound over open nodes

                if (self.UB-self.LB) <= self.epsilon2:
                    break
                
                # set mode to 'enumeration' to accelerate solution
                if self.node_count >= self.node_param and self.UB-self.LB<self.gap_param:
                    self.should_enumerate = True
                
                # An integral LP solution can still have improving columns. Price it again before choosing a fractional edge.
                while best_node.integer_incomplete_sol and best_node in self.node_list:
                    self.present('Continue to solve the incompletely solved node.')
                    self.solve_node(best_node)
                    self.refresh_global_lb()
                
                if best_node not in self.node_list: # have pruned in solve_node
                    self.refresh_global_lb()
                    del best_node
                    continue # re-select the node to split
                
                self.split_node(best_node) # inside this solve two chile nodes
                self.present(f'Have split and remove node with LB {best_LB}')

                self.node_list.remove(best_node)
                self.refresh_global_lb()
                self.present(f'UB and LB: {self.UB} {self.LB}')
                del best_node

        except TimeoutError:
            timed_out = True
            self.present('Time limit reached and return the current incumbent.')
            if self.LB == -float('inf'):
                self.certify_missing_lb()
            self.final_optimality_gap = self.compute_optimality_gap()
            return self.incumbent_sol, self.UB, self.incumbent_column_set(), self.f, False, self.node_count, self.root_optimality_gap, self.final_optimality_gap, self.time_find_sol

        
        # final update of LB
        if not self.node_list and self.UB < float('inf'):
            self.refresh_global_lb()
            # self.present(f'Final update LB to {self.LB}')
        if self.LB == -float('inf'):
            self.certify_missing_lb()

        self.present('Branch and price solved!')
        self.final_optimality_gap = self.compute_optimality_gap()
        # self.log_bounds()
        
        return self.incumbent_sol, self.UB, self.incumbent_column_set(), self.f, True, self.node_count, self.root_optimality_gap, self.final_optimality_gap, self.time_find_sol
