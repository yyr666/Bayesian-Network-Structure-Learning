import numpy as np
import time
import copy

from diving_heuristic import DivingHeuristic
from node import Node
from column_generation import column_generation
from row_generation import row_generation
from branching_rule import branching_rule
from split_node import split_node


class Branch_and_Price:
    """
    Main class for the Branch and Price algorithm for Bayesian Network Structural Learning.
    Combines Column Generation, Row Generation, and Branch and Bound.
    """
    def __init__(self, data, regu_Lambda, method, time_limit, save_path):
        """
        Initialize the Branch and Price solver.
        
        Args:
            data: Data object containing dataset and metadata.
            regu_Lambda (float): Regularization parameter for scoring.
            method (str): Method identifier for heuristic pricing (e.g., 'DCA').
            time_limit (float): Time limit for the solver in seconds.
            save_path (str): Path to save logs and results.
        """
        self.data = data
        self.data_type = data.data_type
        self.regu_Lambda = regu_Lambda
        self.method = method
        self.time_limit = time_limit
        self.K = None # represent the set of candidate parent sets (patterns)
        self.C_set = [] # set of clusters for acyclicity constraints
        self.save_path_1 = save_path + 'b&p.txt' # for saving algorithm outputs
        self.save_path_2 = save_path + '_Exact_Pricing_Log.txt' # for saving Gurobi outputs
        self.evaluation_time = 0
        self.separation_time = 0
        self.column_generation_time = 0
        self.UB = -float('inf') # Upper Bound (from integer solution)
        self.LB = float('inf') # Lower Bound (from relaxed solution)
        self.incumbent_sol = None # best integer solution found so far
        self.epsilon = 1e-6 # tolerance for floating point comparisons
        self.node_list = [] # List of open nodes in the B&B tree
        self.node_count = 0 # Counter for number of nodes processed
        self.f = None # File handler for logging

# order of function called: solve(), 
#                           solve_node(), column_generation(), row_generation()
#                           split_node(), branching_rule()

#------------------------FUNC: Column Generation------------------------------
    
    def column_generation(self, node, exact):
        """
        Perform column generation for a given node.
        Finds new parent set patterns with negative reduced cost to add to the Master Problem.
        """
        return column_generation(self, node, exact)

#----------------------------FUNC: Row Generation-----------------------

    def row_generation(self, node): # ensure no violation
        """
        Perform row generation for a given node.
        Identifies violated cluster constraints (cycles) and adds them to the Master Problem.
        """
        return row_generation(self, node)
    
#-------------------------------FUNC: Strong Branching-------------------------

    def branching_rule(self, node):
        """
        Select the best branching variable using strong branching.
        Evaluates the impact of fixing edges on the lower bound.
        """
        return branching_rule(self, node)
    
#----------------------------FUNC: Solve Node--------------------------------------

    def solve_node(self, node): # self: current branch and price instance
        """
        Process a single node in the Branch-and-Bound tree.
        Iteratively performs Column Generation and Row Generation to solve the LP relaxation.
        Prunes the node if possible, checks for integrality, or adds it to the list for splitting.

        Args:
            node (Node): The node to be solved.
        """
        # solve the current node，and decide whether prune it or add into list
        n = self.data.n
        print('Obligatory edges')
        self.f.write('Obligatory edges\n')
        print(node.obligatory_parent)
        self.f.write(str(node.obligatory_parent)+'\n')
        print('Forbidden edges')
        self.f.write('Forbidden edges\n')
        print(node.forbid_parent)
        self.f.write(str(node.forbid_parent)+'\n')
        cg_time = 0
        rg_time = 0
        exact_pricing_time = 0
        node.completely_solved = False
        node.integer_incomplete_sol = False
    
        while True:
            # heuristic CG
            cg_time_1 = time.time()
            new_column_found = self.column_generation(node, exact=False)
            cg_time_2 = time.time()
            # RG
            rg_time_1 = time.time()
            new_cluster_found = self.row_generation(node)
            rg_time_2 = time.time()
            cg_time += cg_time_2 - cg_time_1
            rg_time += rg_time_2 - rg_time_1
            
            if not new_column_found and not new_cluster_found:
                break

        # After the CG and RG iterations, do exact pricing once
        cg_time_1 = time.time()
        pricing_objs, master_obj, exact_pricing_time = self.column_generation(node, exact=True)
        cg_time_2 = time.time()
        node.completely_solved = (min(pricing_objs)>-self.epsilon)
        node.val = sum(pricing_objs)+master_obj
        
        cg_time += cg_time_2 - cg_time_1
        
        print('The node has Lower Bound ', node.val, ' and master objective ', master_obj)
        self.f.write('The node has Lower Bound '+str(node.val)+' and master objective '+str(master_obj)+'\n')

        # prune by bound or dual fixing
        if node.val > self.UB: # the LP solution is worse than current best integer solution
            print('Node is pruned.')
            self.f.write('Node is pruned.\n')
            if node in self.node_list:
                self.node_list.remove(node)
            del node # prune this node
        elif node.completely_solved:
            print('Node is exactly solved.')
            self.f.write('Node is exactly solved.\n')
            # check integrality
            integer_solution = True
            for sol in node.sol_X:
                round_sol = np.round(sol)
                if (abs(sol-round_sol) > self.epsilon).any(): # integer solution
                    integer_solution = False
            if integer_solution: # already node.val < UB
                self.incumbent_sol = node.sol_X # update incumbent (integer) solution
                self.UB = node.val # update upper bound, already have val < UB
                print('Update UB to ', self.UB)
                self.f.write('Update UB to '+str(self.UB)+'\n')
                if node in self.node_list:
                    self.node_list.remove(node)
                del node
            else: # a fractional solution
                if node not in self.node_list:
                    self.node_list.append(node)
                print('Node is added to the splitting list.')
                self.f.write('Node is added to the splitting list.\n')
                print('Currently Node List has ', len(self.node_list), ' elements.')
                self.f.write('Currently Node List has '+str(len(self.node_list))+' elements.\n')
    
        # node incompletely solved    
        else:
            # check whether gets integer solution
            integer_solution = True
            for sol in node.sol_X:
                round_sol = np.round(sol)
                if (abs(sol-round_sol) > self.epsilon).any(): # integer solution
                    integer_solution = False
            if integer_solution:
                node.integer_incomplete_sol = True
                if self.UB > master_obj:
                    self.UB = master_obj
                    print('Update UB by incomplete integer solution.')
                    self.f.write('Update UB by incomplete integer solution.\n')
                print('The node has incompletely solved int sol')
                self.f.write('The node has incompletely solved int sol\n')

            print('Node is inexactly solved.')
            self.f.write('Node is inexactly solved.\n')
            if node not in self.node_list:
                self.node_list.append(node)
                print('Node is added to the splitting list.')
                self.f.write('Node is added to the splitting list.\n')
            print('Currently Node List has ', len(self.node_list), ' elements.')
            self.f.write('Currently Node List has '+str(len(self.node_list))+' elements.\n')
        
        self.node_count += 1
        if self.node_count % 10 == 0:
            print('Have solved ', self.node_count, ' nodes.')
            self.f.write('Have solved '+str(self.node_count)+' nodes.\n')
        print('Total Column Generation Time: ', cg_time)
        self.f.write('Total Column Generation Time: '+str(cg_time)+'\n')
        print('Total Row Generation Time: ', rg_time)
        self.f.write('Total Row Generation Time: '+str(rg_time)+'\n')
        print('Total Exact Pricing Time: ', exact_pricing_time)
        self.f.write('Total Exact Pricing Time: '+str(exact_pricing_time)+'\n')

#--------------------FUNC: Split Node and Solve Child Nodes---------------

    def split_node(self, current_node):
        """
        Split the current node into child nodes based on the branching rule.
        """
        return split_node(self, current_node)
           
#-------------------------FUNC: Solve the Tree, Best Bound Search--------------------

    def solve(self):
        """
        Main loop to solve the problem.
        1. Initialize with Diving Heuristic to get initial UB.
        2. Create root node.
        3. Iterate through nodes using Best Bound Search strategy.
        """
        with open(self.save_path_1, 'w') as f:
            pass
        with open(self.save_path_2, 'w') as f:
            pass

        self.f = open(self.save_path_1, 'w')
        # Diving Heuristic to find a feasible solution and initialize UB
        dh = DivingHeuristic(self.data, self.regu_Lambda, self.method, self.save_path_1)
        start = time.time()
        self.K, self.C_set, self.UB, self.incumbent_sol = dh.diving_heuristic_solve()
        end = time.time()
        print('Total time for diving: ', round(end-start),2)
        self.f.write('Total time for diving: ' + str(round(end-start,2)) + '\n')
        print('Upper bound by diving: ', self.UB)
        self.f.write('Upper bound by diving: ' + str(self.UB) + '\n')

        # start branch and price
        time1 = time.time()
        root_node = Node({}, {}, {})
        for i in range(self.data.n):
            root_node.obligatory_parent[i] = set()
            root_node.forbid_parent[i] = set()
            root_node.descendants[i] = set()
        for i in range(self.data.n):
            root_node.forbid_parent[i].add(i)
        self.solve_node(root_node)
        # if root_node.completely_solved: # self.LB: true LB, if not completely solved,
        self.LB = root_node.val  # the node value will be higher than true LB
        print('Get an LB: ', self.LB)
        self.f.write('Get an LB: '+str(self.LB))
        time2 = time.time()
        self.f.write('Solve root node use ' + str(time2-time1) + 'seconds.\n')

        while self.node_list and (self.UB-self.LB)>self.epsilon:
            # best bound search from node list
            best_LB = float('inf')
            for node in self.node_list:
                print(node.val,'==')
                if node.val < best_LB:
                    best_node = node
                    best_LB = node.val
            print('----------------------------')
            self.f.write('-------------------------------\n')
            print('Select node with LP bound ', best_LB)
            self.f.write('Select node with LP bound '+str(best_LB)+'\n')

            if best_node.completely_solved:
                self.LB = best_LB
                print('Update LB to ', best_LB)
                self.f.write('Update LB to '+str(best_LB)+'\n')
            else:
                try:
                    while best_node.integer_incomplete_sol:
                        print('Continue to solve the incompletely solved node.')
                        self.f.write('Continue to solve the incompletely solved node.\n')
                        self.solve_node(best_node)
                        self.LB = best_node.val
                except NameError: # best_node pruned
                    print('best node pruned')
                    continue # skip splitting node, back to best bound search
            
            if (self.UB-self.LB)<=self.epsilon:
                break

            self.split_node(best_node)
            self.node_list.remove(best_node)
            del best_node
            print('Have split and remove node with LB ', best_LB)
            self.f.write('Have split and remove node with LB '+str(best_LB)+'\n')
            print('UB and LB: ', self.UB, self.LB)
            self.f.write('UB and LB: '+str(self.UB)+' '+str(self.LB)+'\n')
            
        print('Branch and price solved!')
        self.f.write('Branch and price solved!\n')
        # print(self.incumbent_sol)
        # print(self.UB)
        return self.incumbent_sol, self.UB, self.K, self.f
