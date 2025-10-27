import numpy as np
import time
import copy
import sys

from master_problem import MasterProblem
from dca_solver import DCASolver
from Exact_pricing import ExactPricingSolver
from separation_problem import SeparationProblem
from diving_heuristic import DivingHeuristic


class Node:
    def __init__(self, obligatory_parent, forbid_parent, descendants):
        self.n = len(obligatory_parent.keys())
        self.obligatory_parent = obligatory_parent # {i: {j1, j2,...}}
        self.forbid_parent = forbid_parent # {i: {j1, j2, ...}}
        self.descendants = descendants
        self.sol_X = None
        self.sol_x = None
        self.val = None # the LP bound for this node
    
    def __str__(self):
        return str(self.fixed_edge_dict)
    
    def set_hierarchy(self, i, j): # when forcing i<-j
        for low_index in range(self.n):
            for high_index in range(self.n):
                if ((low_index==i or low_index in self.descendants[i])
                    and (high_index==j or j in self.descendants[high_index])):
                    self.forbid_parent[high_index].add(low_index)


class Branch_and_Price:
    def __init__(self, data, regu_Lambda, method, time_limit, save_path):
        
        self.data = data
        self.data_type = data.data_type
        self.regu_Lambda = regu_Lambda
        self.method = method
        self.time_limit = time_limit
        self.K = None # represent the set of candidate parent sets
        self.C_set = []
        self.save_path_1 = save_path + 'b&p.txt' # for saving algorithm outputs
        self.save_path_2 = save_path + '_GurobiLog.txt' # for saving Gurobi outputs
        self.evaluation_time = 0
        self.separation_time = 0
        self.pricing_time = 0
        self.UB = float('inf') # by diving, integer solution
        self.LB = -float('inf') # by exact node solution
        self.incumbent_sol = None # best integer solution
        self.epsilon = 1e-6
        self.node_list = [] # storing node to compare their bounds
        self.node_count = 0
        self.f = None
        
    def column_generation(self, node, exact):
        n = self.data.n
        obl_edge = node.obligatory_parent
        forb_edge = node.forbid_parent

        print('Start Column Generation')
        self.f.write('Start Column Generation\n')

        new_column_found = False # in the whole CG process, whether find a new column
        while True:
            rc_negative = [True]*n 
            # iteratively solve master and pricing problem
            for i in range(n):
                # Master Problem----------------------------
                print('solve master problem')
                mp = MasterProblem(self.data, self.K, self.C_set, self.regu_Lambda, self.save_path_2,
                               None, obl_edge, forb_edge) # try to reuse the model
                master_model, X, x = mp.solve()
                sol_X = [np.array([var.X for var in var_list]) for var_list in X]
                available_choice = {} # choice of patterns for initialization in DCA
                # set the init value for pricing problem
                available_choice[i] = np.argmax(sol_X[i])
                duals = master_model.getAttr('Pi', master_model.getConstrs())

                # Pricing problem--------------------------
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
                init_pattern = self.K[i][init_choice,:] # for warm-start initialization in DCA

                if exact: # exact pricing
                    print('exact pricing for node ', i)
                    exactsolver = ExactPricingSolver(self.data, self.K, i,
                                                        init_pattern, duals, self.C_set,
                                                        1e6, 1e-6, self.regu_Lambda,
                                                        obl_edge, forb_edge)
                    self.K, _, pricing_obj, _ = exactsolver.solve()
                    self.f.write("Exact pricing for node "+str(i)+' , obj '+str(pricing_obj)+'\n')

                else: # heuristic (DCA) pricing
                    print('heuristic pricing for node ', i)
                    dcasolver = DCASolver(self.data, 
                                    self.K, i, init_pattern, duals, self.C_set, 1e5, 1e5, 1e-6, 1e-4, self.regu_Lambda, 
                                    obl_edge, forb_edge)
                    self.K, _, pricing_obj, _ = dcasolver.solve()
                    self.f.write("Heuristic pricing for node "+str(i)+' , obj '+str(pricing_obj)+'\n')

                # ensure no repeat patterns, while preserve the order
                unique_indices = np.unique(self.K[i],axis=0,return_index=True)[1] # avoid repetition
                self.K[i] = self.K[i][np.sort(unique_indices)]

                print("Pricing Objective ", pricing_obj)
                
                
                if pricing_obj >= -self.epsilon:
                    rc_negative[i] = False # any node has negative reduced cost
                
            if sum(rc_negative)<self.epsilon: # all nodes have nonnegative rc
                print('\n')
                break
            new_column_found = True # not end in one iteration
        return new_column_found


    def row_generation(self, node):
        n = self.data.n
        obl_edge = node.obligatory_parent
        forb_edge = node.forbid_parent

        print('Start Row Generation')
        self.f.write('Start Row Generation\n')
        new_cluster_found = False
        while True:
            print('solve master problem')
            mp = MasterProblem(self.data,self.K,self.C_set,
                               self.regu_Lambda, self.save_path_2,
                               None, obl_edge, forb_edge)
            master_model, X, x = mp.solve()
            sol_X = [np.array([var.X for var in var_list]) for var_list in X]
            sol_x = np.array([[x[i, j].X for j in range(n)] for i in range(n)])
            print('solve separation problem')
            sp = SeparationProblem(sol_X, self.K, self.C_set)
            have_new_cluster, self.C_set = sp.solve()
            if not have_new_cluster: # no violation of the constraints
                break
            new_cluster_found = True
        node.sol_X = sol_X
        node.sol_x = sol_x
        node.val = master_model.objVal # objective for the lastly solved RMLP
        return new_cluster_found

    def branching_rule(self, node):
        print('=======Start Strong Branching=========')
        self.f.write('=======Start Strong Branching=========\n')
        # decision to fix best_i <- best_j
        best_i = None
        best_j = None
        best_score = 0 # initialize as negative
        for i in range(self.data.n):
            for j in range(self.data.n):
                sol_x = node.sol_x[i, j]
                if abs(round(sol_x)-sol_x)<self.epsilon: # integer
                    continue # only consider fractional xij
                if (j not in node.obligatory_parent[i]
                    and j not in node.forbid_parent[i]):
                    # forbid i <- j
                    obl_edge = node.obligatory_parent
                    forb_edge = copy.deepcopy(node.forbid_parent)
                    forb_edge[i].add(j)
                    mp = MasterProblem(self.data, self.K, self.C_set, self.regu_Lambda, self.save_path_2,
                               None, obl_edge, forb_edge)
                    master_model, X, x = mp.solve()
                    # if master_model.Status==2: # optimal
                    delta_1 = max(node.val - master_model.objVal, 0)
                    # fix i <- j
                    obl_edge = copy.deepcopy(node.obligatory_parent)
                    obl_edge[i].add(j)
                    forb_edge = node.forbid_parent
                    mp = MasterProblem(self.data, self.K, self.C_set, self.regu_Lambda, self.save_path_2,
                                    None, obl_edge, forb_edge)
                    master_model, X, x = mp.solve()
                        # if master_model.Status==2: # optimal
                    delta_2 = max(node.val - master_model.objVal, 0)
                    if delta_1 * delta_2 >= best_score:
                        best_score = delta_1 * delta_2
                        best_i = i
                        best_j = j
        print('Strong branching found (i, j): ', best_i, best_j)
        self.f.write('Strong branching found (i, j): '+str(best_i)+'<-'+str(best_j)+'\n')
        print('================================')
        self.f.write('=============================\n')
        return best_i, best_j

    def solve_node(self, node, complete_solved): # self: current branch and price instance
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
        if complete_solved:
            while True:
                new_column_found = self.column_generation(node, True)
                new_cluster_found = self.row_generation(node)
                if (not new_column_found) and (not new_cluster_found):
                    # self.LB = max(self.LB, node.val)
                    break
        else:
            _ = self.column_generation(node, False)
            _ = self.row_generation(node)
        print('The node has Master LP value ', node.val)
        self.f.write('The node has Master LP value '+str(node.val)+'\n')
        if node.val > self.UB: # the LP solution is worse than current best integer solution
            print('Node is pruned.')
            self.f.write('Node is pruned.\n')
            del node # prune this node
        else: # val < UB
            # check integrality
            integer_solution = True
            for sol in node.sol_X:
                round_sol = np.round(sol)
                if (abs(sol-round_sol) > self.epsilon).any(): # integer solution
                    integer_solution = False
            if integer_solution:
                self.incumbent_sol = node.sol_X # update incumbent (integer) solution
                self.UB = node.val # update upper bound, already have val < UB
                print('Update UB to ', self.UB)
                self.f.write('Update UB to '+str(self.UB)+'\n')
                del node
            else: # a fractional solution
                self.node_list.append(node)
                print('Node is added to the splitting list.')
                self.f.write('Node is added to the splitting list.\n')
                print('Currently Node List has ', len(self.node_list), ' elements.')
                self.f.write('Currently Node List has '+str(len(self.node_list))+' elements.\n')
        
        self.node_count += 1
        if self.node_count % 10 == 0:
            print('Have solved ', self.node_count, ' nodes.')
            self.f.write('Have solved '+str(self.node_count)+' nodes.\n')
        

    def split_node(self, current_node):
        # 做branching并分别对两个child node call solve node
        i, j = self.branching_rule(current_node) # choose i <- j
        if (i, j) != None and (j not in current_node.obligatory_parent[i] 
                                and j not in current_node.forbid_parent[i]):
            # fix a forbid
            print('Solve node for forbidding edge ', i, '<-', j)
            self.f.write('Solve node for forbidding edge '+str(i)+'<-'+str(j)+'\n')
            obl = copy.deepcopy(current_node.obligatory_parent)
            forb = copy.deepcopy(current_node.forbid_parent)
            desc = copy.deepcopy(current_node.descendants)
            next_node = Node(obl, forb, desc) # copy the node
            next_node.forbid_parent[i].add(j)
            time_solvenode_1 = time.time()
            self.solve_node(next_node, True)
            time_solvenode_2 = time.time()
            print('Node Solved using ', time_solvenode_2-time_solvenode_1, ' seconds.')
            self.f.write('Node Solved using ' + str(time_solvenode_2-time_solvenode_1)+' seconds.\n')
            print('-------------------------------')
            self.f.write('--------------------------\n')
            # lb1 = next_node.val
            # fix an obligatory
            print('Solve node for forcing edge ', i, '<-', j)
            self.f.write('Solve node for forcing edge '+str(i)+'<-'+str(j)+'\n')
            obl = copy.deepcopy(current_node.obligatory_parent)
            forb = copy.deepcopy(current_node.forbid_parent)
            desc = copy.deepcopy(current_node.descendants)
            next_node = Node(obl, forb, desc) # copy the node
            next_node.obligatory_parent[i].add(j)
            next_node.descendants[j].add(i)
            next_node.set_hierarchy(i, j) # i (and its descendant) cannot be j's parent
            self.solve_node(next_node, True)
            self.f.write('Node Solved using ' + str(time_solvenode_2-time_solvenode_1)+' seconds.\n')
            # lb2 = next_node.val
            # if self.LB < min(lb1, lb2):
            #     self.LB = min(lb1, lb2)
            #     print('Update LB to ', self.LB)
            #     self.f.write('Update LB to '+str(self.LB)+'\n')


    def solve(self):

        self.f = open(self.save_path_1, 'w')
        # Diving Heuristic to find a feasible solution and initialize UB
        dh = DivingHeuristic(self.data, self.regu_Lambda, self.method, self.save_path_1)
        start = time.time()
        self.K, self.C_set, self.UB = dh.diving_heuristic_solve()
        end = time.time()

        print('Total time for diving: ', round(end-start),2)
        self.f.write('Total tme for diving: ' + str(round(end-start,2)) + '\n')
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
        self.solve_node(root_node, True)
        self.LB = root_node.val
        time2 = time.time()
        print('Get an LB: ', self.LB)
        self.f.write('Solve root node use ' + str(time2-time1) + 'seconds.\n')

        while self.node_list and (self.UB-self.LB)>self.epsilon:
            # best bound search #find the lowest? LB
            # 根据node list判断要split的node
            best_LB = float('inf')
            for node in self.node_list:
                if node.val < best_LB:
                    best_node = node
                    best_LB = node.val
            if best_LB < self.LB - self.epsilon:
                print(self.LB, best_LB)
                exit()
            else:
                self.LB = best_LB
            print('Select node with LP bound ', best_LB)
            self.split_node(best_node)
            self.node_list.remove(best_node)
            del best_node
            print('UB and LB: ', self.UB, self.LB)
            self.f.write('UB and LB: '+str(self.UB)+' '+str(self.LB)+'\n')
            
        print('Branch and price solved!')
        self.f.write('Branch and price solved!\n')
        # print(self.incumbent_sol)
        # print(self.UB)
        return self.incumbent_sol, self.UB, self.K, self.f

## Problem: hard to obtain an integer solution
## UB and LB not update, the best bound search found some bound between
## the number of nodes in the list grows endlessly