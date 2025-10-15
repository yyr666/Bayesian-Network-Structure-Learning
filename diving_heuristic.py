import numpy as np
import time
from master_problem import MasterProblem
from dca_solver import DCASolver
from separation_problem import SeparationProblem
from utils import initialize_K
from local_search import local_search
from Exact_pricing import ExactPricingSolver


class DivingHeuristic:
    def __init__(self, data, regu_Lambda, method, save_path):
        
        self.data = data
        self.regu_Lambda = regu_Lambda
        self.method = method
        self.K = None # represent the set of candidate parent sets
        self.C_set = [] # cluster set
        self.save_path_1 = save_path + '.txt' # for saving algorithm outputs
        self.save_path_2 = save_path + '_diving_GurobiLog.txt' # for saving Gurobi outputs
        self.evaluation_time = 0
        self.separation_time = 0
        self.pricing_time = 0
        

    def diving_heuristic_solve(self):
        
        d = self.data
        n = d.n
        ndata = d.ndata
        regu_Lambda = self.regu_Lambda
        self.LP_obj_history = []
        self.K = initialize_K(d) # initialize the candidate parent sets
        pricing_err = 1e-3 # for determining negative reduced cost
        # clean the log file
        with open(self.save_path_2, 'w') as f2:
            pass

        node_fixed = {} # {i: [0,1,0,0]} means choosing the second pattern for i
        fixed_length = 0 # how many nodes have fixed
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
                mp = MasterProblem(d, self.K, self.C_set, regu_Lambda, 
                                   self.save_path_2, node_fixed, None, None)
                master_model, X, x = mp.solve()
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
                        init_pattern = self.K[i][init_choice,:] # for warm-start initialization in DCA

                        if self.method=='DCA': 
                            dcasolver = DCASolver(d, self.K, i, init_pattern, 
                                                  duals, self.C_set, 1e5, 1e5, 1e-6, 1e-4, 
                                                  regu_Lambda, None, None)
                            self.K, pattern, pricing_obj, eval_time = dcasolver.solve()
                        if self.method=='Exact':
                            exactsolver = ExactPricingSolver(d, self.K, i, init_pattern, duals, 
                                                             self.C_set, 1e5, 1e-6, regu_Lambda)
                            self.K, pattern, pricing_obj, eval_time = exactsolver.solve()
                        
                        self.evaluation_time += eval_time # total evaluation time in Lovasz extension functions
                        
                        unique_indices = np.unique(self.K[i],axis=0,return_index=True)[1] # avoid repetition
                        self.K[i] = self.K[i][np.sort(unique_indices)]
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
                
                mp = MasterProblem(d,self.K,self.C_set,regu_Lambda, self.save_path_2, 
                                   node_fixed, None, None)
                master_model, X, x = mp.solve()
                sol_X = [np.array([var.X for var in var_list]) for var_list in X]
                
                sp = SeparationProblem(sol_X, self.K, self.C_set)
                have_new_cluster, self.C_set = sp.solve()
                if not have_new_cluster: # no violation of the constraints
                    break
            separation_part_end_time = time.time()
            self.separation_time += separation_part_end_time - separation_part_start_time
            obj = master_model.objVal # objective for the lastly solved RMLP
            self.LP_obj_history.append(round(obj, 2))

            # round the largest fractional solution x to 1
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

            fixed_length = len(node_fixed.keys())
            if fixed_length==n:
                break
        
        # # After the diving iterations
        # self.graph = np.zeros((n, n))
        # for i in range(n):
        #     xi = node_fixed[i] # the choice vector
        #     chosen_index = np.where(xi==1)[0][0]
        #     self.graph[i, :] = self.K[i][chosen_index, :]
            
        # self.BIC_score = -obj # calculate BIC score from objective
        # if self.data_type=='C':
        #     self.BIC_score -= n*np.log(ndata)
        # f = self.print_result()
        # return self.graph, f
        return self.K, self.C_set, obj
        
        
    
    def print_result(self):
        d = self.data
        n = d.n
        f = open(self.save_path_1, 'w')
        print('Number of Patterns for each node')
        f.write('Number of Patterns for each node\n')
        for i in range(n):
            print(len(self.K[i]),end=' ')
            f.write(str(len(self.K[i])) + ' ')
        print()
        f.write('\n')
        print('Number of clusters: ', len(self.C_set))
        f.write('Number of clusters: ' + str(len(self.C_set)))
        f.write('\n')
        print('Graph:\n', self.graph)
        print('LP objective history:\n', self.LP_obj_history)
        # print('IP objective history:\n', self.IP_obj_history)
        print('BIC score: ', round(self.BIC_score, 2))
        print('Evaluation time in DCA: ', self.evaluation_time)
        f.write('Graph:\n' + str(self.graph) + '\n')
        f.write('LP objective history:\n' + str(self.LP_obj_history) + '\n')
        # f.write('IP objective history:\n' + str(self.IP_obj_history) + '\n')
        f.write('BIC score: ' + str(round(self.BIC_score, 2)) + '\n')
        f.write('Evaluation time in DCA: ' + str(round(self.evaluation_time,2)) + '\n')
        f.write('Pricing time: ' + str(round(self.pricing_time,2)) + '\n')
        f.write('Separation time: ' + str(round(self.separation_time,2)) + '\n')
        f.write('Find cycle time: ' + str(round(self.findcycle_time,2)) + '\n')
        return f
        