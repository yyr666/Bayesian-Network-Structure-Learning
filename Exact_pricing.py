import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB
import continuous_scores
import discrete_scores
import time


# Price the parent set of one child against fixed master duals. The binary vector x
# omits the child. Returned patterns restore the zero at index i for the shared pool.
class ExactPricingSolver:
    def __init__(self, bp, i, init_pattern, duals, obl_edge, forb_edge):
        self.bp = bp
        self.data = bp.data
        self.data_type = self.data.data_type
        self.K = bp.K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = bp.C_set
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge
        self.regu_Lambda = bp.regu_Lambda
        self.lambda_C = self.duals[self.data.n:self.data.n+len(self.C_set)]
        self.lambda_Xx = self.duals[self.data.n+len(self.C_set):]
        self.err = bp.epsilon2
        self.save_path = bp.save_path_2
        self.time_limit = bp.remaining_time()
        self.node_count = bp.node_count
        self.UB = bp.UB
        self.LB = bp.LB
        self.threshold = 0.5
        self.should_enumerate = bp.should_enumerate
        self.small_parent_set = getattr(bp, 'small_parent_set', 3)
        self.evaluation_time = 0.0

    # def _stats_file_path(self):
    #     if self.save_path.endswith(".txt"):
    #         return self.save_path[:-4] + "_stats.txt"
    #     return self.save_path + "_stats.txt"

    def g1(self, x):
        start_time = time.time()
        n = self.data.n
        if self.data_type=='C':
            res = continuous_scores.g1(self.data, x, self.i, self.regu_Lambda)
        else:
            res = discrete_scores.g1(self.data, x, self.i)
        self.evaluation_time += time.time() - start_time
        return res
    
    def g(self, x):
        start_time = time.time()
        n = self.data.n
        if self.data_type=='C':
            res = continuous_scores.g(self.data, x, self.i, self.C_set, self.lambda_C, self.lambda_Xx, self.regu_Lambda)
        else:
            res = discrete_scores.g(self.data, x, self.i, self.C_set, self.lambda_C, self.lambda_Xx)
        self.evaluation_time += time.time() - start_time
        return res
        
        
    def h(self, x):
        start_time = time.time()
        if self.data_type=='C':
            res = continuous_scores.h(self.data, x, self.i)
        else:
            res = discrete_scores.h(self.data, x, self.i, self.regu_Lambda)
        self.evaluation_time += time.time() - start_time
        return res

    def rho(self, x):
        start_time = time.time()
        if self.data_type=='C':
            res = continuous_scores.rho(self.data, x, self.i)
        else:
            res = discrete_scores.rho(self.data, x, self.i, self.regu_Lambda)
        self.evaluation_time += time.time() - start_time
        return res

    def rho2(self, x):
        start_time = time.time()
        if self.data_type=='C':
            res = continuous_scores.rho2(self.data, x, self.i)
        else:
            res = discrete_scores.rho2(self.data, x, self.i, self.regu_Lambda)
        self.evaluation_time += time.time() - start_time
        return res


    # Return a full parent indicator, its reduced cost and the reduced costs evaluated
    # at integer callback candidates. Qualifying candidates are appended directly to K[i].
    def solve(self):
        self.bp.check_time_limit()
        d = self.data
        n = d.n
        ndata = d.ndata
        i = self.i

        if self.data_type=='C':
            constant_g = np.log(np.var(d.data[:,i]))
        else:
            constant_g = discrete_scores.entropy_dict[str([i])]

        # figure out C set for this problem with i
        Ci_set = []
        lambda_Ci = []
        for c_index in range(len(self.C_set)):
            C = self.C_set[c_index]
            if i in C:
                Ci_set.append(C)
                lambda_Ci.append(self.lambda_C[c_index])
        lambda_Xx = np.array([self.lambda_Xx]).reshape(d.n,d.n)
        lambda_Xx_i = lambda_Xx[i, :]
        lambda_Xx_i = np.delete(lambda_Xx_i, i)
        
        # In enumeration mode, the absolute incumbent gap also admits columns with positive reduced cost.
        if self.should_enumerate:
            gap_val = self.UB - self.LB
            rc_cutoff = max(0, gap_val)
        else:
             rc_cutoff = 0

        # initialize Gurobi model
        model = Model()
        model.Params.LogToConsole = 0
        model.Params.LogFile = self.save_path
        model.Params.Threads = 1
        model.Params.lazyConstraints = 1
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        model.setParam('MIPGap', 1e-9)
        model.Params.TimeLimit = self.time_limit
        model.update()

        x = model.addVars(n-1, name="x", vtype=GRB.BINARY) # integer variable
        z = model.addVar(name="z",vtype=GRB.CONTINUOUS) # for submodular part
        eta = model.addVar(name='eta',vtype=GRB.CONTINUOUS) # for supermodular part
        t = model.addVars(len(Ci_set),name='tc', vtype=GRB.BINARY)
        
        z.setAttr('lb',-GRB.INFINITY)
        z.setAttr('ub', GRB.INFINITY)
        eta.setAttr('lb',-GRB.INFINITY)
        eta.setAttr('ub', GRB.INFINITY)

        if self.data_type=='C':
            model.setObjective(z + 
            gp.quicksum([lambda_Ci[c]*t[c] for c in range(len(Ci_set))])*2/ndata
            + gp.quicksum(lambda_Xx_i[j]*x[j] for j in range(n-1)) * 2/ndata
                - eta, GRB.MINIMIZE)
        else:
            model.setObjective(z + 
            gp.quicksum([lambda_Ci[c]*t[c] for c in range(len(Ci_set))]) /ndata
            + gp.quicksum(lambda_Xx_i[j]*x[j] for j in range(n-1)) /ndata
                - eta, GRB.MINIMIZE)

        # to satisfy the branch requirement
        if self.obl_edge is not None and i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                if j > i:
                    x[j-1].lb = 1
                if j < i:
                    x[j].lb = 1
        if self.forb_edge is not None and i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
                if j > i:
                    x[j-1].ub = 0
                if j < i:
                    x[j].ub = 0

        # add logical constraint associated with lambda_c
        for c in range(len(Ci_set)):
            C = Ci_set[c]
            for j in C:
                if j > i:
                    model.addConstr(t[c]>=x[j-1])
                if j < i:
                    model.addConstr(t[c]>=x[j])

        # add constraint to exclude small parent set
        if self.should_enumerate:
            model.addConstr(gp.quicksum(x[j] for j in range(n-1)) >= self.small_parent_set + 1)

        xk = np.array(self.init_pattern, copy=True)

        # ensure xk satisfy the branch requirements
        if self.obl_edge is not None and i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                xk[j] = 1
        if self.forb_edge is not None and i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
                xk[j] = 0
        xk = np.delete(xk, i) # n-1 dim
        x0 = xk.copy()       

        # Bound z from below with a subgradient of g1. The two upper bounds on eta below
        # use the add/remove marginals of h and are tight at the chosen binary pattern.
        _, sk = self.g1(xk)
        model.addConstr(z >= gp.quicksum([(sk[j]) * x[j] for j in range(n-1)]) + constant_g)

        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        eta_const = self.h(xk)[0]
        eta_coeffs1 = self.rho2(np.ones(n-1)) * xk
        eta_coeffs2 = self.rho(xk) * (1-xk)
        eta_coeffs3 = self.rho2(xk) * xk
        eta_coeffs4 = self.rho(np.zeros(n-1)) * (1-xk)
            
        model.addConstr(eta <= eta_const - gp.quicksum([eta_coeffs1[j]*(1-x[j]) for j in range(n-1)])
                                + gp.quicksum([eta_coeffs2[j]*x[j] for j in range(n-1)]))
        
        model.addConstr(eta <= eta_const - gp.quicksum([eta_coeffs3[j]*(1-x[j]) for j in range(n-1)])
                                + gp.quicksum([eta_coeffs4[j]*x[j] for j in range(n-1)]))


        xk = ((sk) < 0) * 1
        _, sk = self.g1(xk)
        model.addConstr(z >= gp.quicksum([(sk[j]) * x[j] for j in range(n-1)]) + constant_g)

        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        eta_const = self.h(xk)[0]
        eta_coeffs1 = self.rho2(np.ones(n-1)) * xk
        eta_coeffs2 = self.rho(xk) * (1-xk)
        eta_coeffs3 = self.rho2(xk) * xk
        eta_coeffs4 = self.rho(np.zeros(n-1)) * (1-xk)
        model.addConstr(eta <= eta_const - gp.quicksum([eta_coeffs1[j]*(1-x[j]) for j in range(n-1)])
                                + gp.quicksum([eta_coeffs2[j]*x[j] for j in range(n-1)]))

        model.addConstr(eta <= eta_const - gp.quicksum([eta_coeffs3[j]*(1-x[j]) for j in range(n-1)])
                                + gp.quicksum([eta_coeffs4[j]*x[j] for j in range(n-1)]))

       
             
        # Flag to track if we found the optimal solution
        self.found_optimal = False
        self.optimal_x = xk
        self.optimal_obj = float('inf') # This tracks the best TRUE objective found
        self.found_rcs = []
        self.no_good_cuts_count = 0
        self.lazy_constraints_count = 0

        def add_lazy(constr):
            model.cbLazy(constr)
            self.lazy_constraints_count += 1

        # At a fractional relaxation, separate the lower bound on z. At an integer candidate,
        # also check both upper bounds on eta and evaluate the binary pattern with g - h.
        def cb(model, where):

            if self.bp is not None:
                try:
                    self.bp.check_time_limit()
                except TimeoutError:
                    model.terminate()
                    return

            # MIPNODE--------------------------------------------------------
            if where == GRB.Callback.MIPNODE:
                self.bp.check_time_limit()

                if (model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.status.OPTIMAL):

                # Submodular Part Cutting Plane
                    xk = np.array(list(model.cbGetNodeRel(x).values()))
                    z_sol = model.cbGetNodeRel(z)
                    eta_sol = model.cbGetNodeRel(eta)
                    _, sk = self.g1(xk)
                    if z_sol < np.sum((sk[j]) * xk[j] for j in range(n-1)) + constant_g - 1e-10:
                        add_lazy(z >= gp.quicksum((sk[j]) * x[j] for j in range(n-1)) + constant_g)

                        
            # MIPSOL---------------------------------------------------       
            elif where == GRB.Callback.MIPSOL: # an (integer) incumbent
                self.bp.check_time_limit()

                xk = np.array(list(model.cbGetSolution(x).values()))
                z_sol = model.cbGetSolution(z)
                eta_sol = model.cbGetSolution(eta)
                _, sk = self.g1(xk)
                
                # Submodular Part Cutting Plane
                violate_z = False
                if z_sol < np.sum((sk[j]) * xk[j] for j in range(n-1)) + constant_g - 1e-10:
                    violate_z = True
                    add_lazy(z >= gp.quicksum((sk[j]) * x[j] for j in range(n-1)) + constant_g)


                # Supermodular Part Cutting Plane
                xk_int = np.round(xk)
        
                eta_const = self.h(xk_int)[0]
                eta_coeffs1 = self.rho2(np.ones(n-1)) * xk_int
                eta_coeffs2 = self.rho(xk_int) * (1-xk_int)
                eta_coeffs3 = self.rho2(xk_int) * xk_int
                eta_coeffs4 = self.rho(np.zeros(n-1)) * (1-xk_int)
                violate_eta = False
                if eta_sol > (eta_const - np.sum([eta_coeffs1[j]*(1-xk[j]) for j in range(n-1)])
                                        + np.sum([eta_coeffs2[j]*xk[j] for j in range(n-1)])) + 1e-10:
                    violate_eta = True
                    add_lazy(eta <= eta_const - gp.quicksum([eta_coeffs1[j]*(1-x[j]) for j in range(n-1)])
                                        + gp.quicksum([eta_coeffs2[j]*x[j] for j in range(n-1)]))
                
                if eta_sol > (eta_const - np.sum([eta_coeffs3[j]*(1-xk[j]) for j in range(n-1)])
                                        + np.sum([eta_coeffs4[j]*xk[j] for j in range(n-1)])) + 1e-10:
                    violate_eta = True
                    add_lazy(eta <= eta_const - gp.quicksum([eta_coeffs3[j]*(1-x[j]) for j in range(n-1)])
                                        + gp.quicksum([eta_coeffs4[j]*x[j] for j in range(n-1)]))
                
                # Check RC and add to pool----------------------------------
                
                # Convert g - h back to master-objective units before comparing this integer pattern with the pool cutoff.
                val_g_xk = self.g(xk_int)[0]
                val_h_xk = self.h(xk_int)[0]
                if self.data_type=='C':
                    rc_k = (val_g_xk-val_h_xk)* ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
                else:
                    rc_k = (val_g_xk-val_h_xk)* ndata - self.duals[i]

                # Add to pool if good enough
                if rc_k < rc_cutoff - self.err:
                    self.K[i] = np.vstack((self.K[i], np.insert(xk_int, i, 0)))
                self.found_rcs.append(rc_k)
                
                # Enumerate-----------------------------------------------
                if self.should_enumerate:
                    obj_bound = model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                    if self.data_type == 'C':
                         rc_bound = obj_bound * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
                    else:
                         rc_bound = obj_bound * ndata - self.duals[i]

                    if not violate_z and not violate_eta:
                        self.found_optimal = True
                        current_val = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                        if current_val < self.optimal_obj:
                            self.optimal_x = xk_int
                            self.optimal_obj = current_val
                            # Exclude this recorded pattern by requiring at least one binary choice to change.
                            ones_indices = np.where(xk_int > 0.5)[0]
                            zeros_indices = np.where(xk_int <= 0.5)[0]
                            print('Add a no-good cut for x= ', xk_int )
                            add_lazy(gp.quicksum(1 - x[j] for j in ones_indices) + 
                                            gp.quicksum(x[j] for j in zeros_indices) >= 1)
                            self.no_good_cuts_count += 1
                    if rc_bound > rc_cutoff - self.err:
                        model.terminate()

        model.optimize(cb)
        
        self.bp.check_time_limit()

        # A time-limited solve has no final pricing result for the calling node.
        if model.Status == GRB.TIME_LIMIT:
            model.dispose()
            raise TimeoutError('Exact pricing reached the time limit')

            
        if (not self.should_enumerate) and model.Status != GRB.OPTIMAL:
            status = model.Status
            model.dispose()
            raise RuntimeError(f'Exact pricing did not solve to optimality; Gurobi status {status}')

        if self.should_enumerate:
            print(f"Added {self.no_good_cuts_count} no-good cuts.")
            with open(self.save_path, 'a') as f:
                f.write(f"Added {self.no_good_cuts_count} no-good cuts.\n")
            val_g_final = self.g(self.optimal_x)[0] # use original opt sol (cutted)
            val_h_final = self.h(self.optimal_x)[0]
            final_obj = val_g_final - val_h_final

        else:
            self.optimal_x = np.array([x[k].X for k in range(n-1)])
            final_obj = model.ObjVal

        x_final = np.insert(self.optimal_x, i, 0)

        with open(self.save_path, 'a') as f:
            f.write(f"Total evaluation time: {self.evaluation_time}\n")

        if self.data_type == 'C':
            rc_final = final_obj* ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
            pricing_obj = rc_final
        else:
            rc_final = final_obj* ndata - self.duals[i]
            pricing_obj = rc_final
            
        model.dispose()
        return x_final, pricing_obj, self.found_rcs
