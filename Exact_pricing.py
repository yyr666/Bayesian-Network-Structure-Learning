import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB
import continuous_scores
import discrete_scores
from continuous_scores import evaluated_permutation, evaluated_hl, evaluated_rho
# from continuous_scores import quick_subgrad_2
import time


class ExactPricingSolver:
    def __init__(self, data, K, i, init_pattern, duals, C_set, err, regu_Lambda, obl_edge, forb_edge, save_path):
        self.data = data
        self.data_type = data.data_type
        self.K = K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = C_set
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge
        self.regu_Lambda = regu_Lambda
        self.lambda_C = self.duals[self.data.n:self.data.n+len(self.C_set)]
        self.lambda_Xx = self.duals[self.data.n+len(self.C_set):]
        self.err = err
        self.save_path = save_path
        self.threshold = 0.5

    def g(self, x):
        n = self.data.n
        if self.data_type=='C':
            return continuous_scores.g(self.data, x, self.i, self.C_set, self.lambda_C, self.lambda_Xx, self.regu_Lambda)
        else:
            return discrete_scores.g(self.data, x, self.i, self.C_set, self.duals[n:])
        
    def h(self, x):
        if self.data_type=='C':
            return continuous_scores.h(self.data, x, self.i)
        else:
            return discrete_scores.h(self.data, x, self.i, self.regu_Lambda)

    def linear_subgrad(self):
        if self.data_type=='C':
            return continuous_scores.linear_subgrad(self.data, self.i)
        else:
            return discrete_scores.linear_subgrad(self.data, self.i, self.regu_Lambda)

    def solve(self):

        d = self.data
        n = d.n
        ndata = d.ndata
        i = self.i
        # for testing reduced cost = 0
        x0 = self.init_pattern
        x0 = np.delete(x0, i)

        self.count_1, self.count_2, self.count_3, self.count_4, self.count_5 = (0,0,0,0,0)

        if self.data_type=='C':
            constant_g = np.log(np.var(d.data[:,i]))
            hl = continuous_scores.h_linear
            rho = continuous_scores.rho
            
        else:
            constant_g = discrete_scores.entropy_dict[str([i])]
            hl = discrete_scores.h_linear
            rho = discrete_scores.rho
        
        # initialize Gurobi model
        model = Model()
        model.Params.LogToConsole = 0
        model.Params.LogFile = self.save_path
        # model.Params.OutputFlag = 0
        model.Params.Threads = 1
        # model.setParam('NumericFocus', 3)
        model.Params.lazyConstraints = 1
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        model.setParam('MIPGap', 1e-9)
        model.update()

        x = model.addVars(n-1, name="x", vtype=GRB.BINARY) # integer variable
        z = model.addVar(name="z",vtype=GRB.CONTINUOUS) # for submodular part
        eta = model.addVar(name='eta',vtype=GRB.CONTINUOUS) # for supermodular part

        z.setAttr('lb',-GRB.INFINITY)
        z.setAttr('ub', GRB.INFINITY)
        eta.setAttr('lb',-GRB.INFINITY)
        eta.setAttr('ub', GRB.INFINITY)

        model.setObjective(z - eta, GRB.MINIMIZE)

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

         # add initial constraint to prevent unbounded solution
        sl = self.linear_subgrad()    
        xk = self.init_pattern

        # ensure xk satisfy the branch requirements
        if self.obl_edge is not None and i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                xk[j] = 1
        if self.forb_edge is not None and i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
               xk[j] = 0
        xk = np.delete(xk, i) # n-1 dim

        # add initial constraints
        _, sk = self.g(xk)
        model.addConstr(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        model.addConstr(eta <= hl(d, xk, i) + gp.quicksum(rho(d, xk, i)[j]*x[j] for j in range(n-1)))

        xk = ((sk+sl) < 0) * 1
        _, sk = self.g(xk)
        model.addConstr(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        model.addConstr(eta <= hl(d, xk, i) + gp.quicksum(rho(d, xk, i)[j]*x[j] for j in range(n-1)))


         # Calculate Violate Matrix ---------------------------------------------
        Violate_mtx = []
        sigma_ls = list(evaluated_permutation.keys())
        # for sigma in sigma_ls[len(sigma_ls)-100:]:
        for sigma in sigma_ls:
            sigma = eval(sigma)
            if i not in sigma: # in pricing problem for node i
                s_test = evaluated_permutation[str(sigma)] + continuous_scores.quick_subgrad_2(self.data, i, sigma, self.C_set, self.lambda_C, self.lambda_Xx)
                Violate_mtx.append(np.concatenate((s_test+sl, [-1]), 0))
        Violate_mtx = np.array(Violate_mtx)
        
        # Get root node LP relaxation solution--------------------------------
        # Temporarily change to continuous variable
        original_types = {}
        for var in model.getVars():
            original_types[var] = var.vtype
            var.vtype = GRB.CONTINUOUS  

        self.time_0 = time.time()
        # Solve LP relaxation
        model.optimize()

        # Restore the variable type
        for var, vtype in original_types.items():
            var.vtype = vtype
        # if model.status == GRB.OPTIMAL:
            # print(f"Root node LP relaxation objective: {model.objVal:.4f}")
        # Get root node solution value
        xk = np.array([x[k].X for k in range(n-1)])
        xk_int = np.round(xk)
        z_sol = z.X
        eta_sol = eta.X

        # Check whether the root node solution is violated and add model constraints
        # Submodular constraint
        Violation = (np.dot(Violate_mtx, np.concatenate((xk, [z_sol]),
                                                                   0)) + constant_g)
        for idx in range(len(Violation)):
            if Violation[idx] > self.threshold:
                self.count_1 += 1
                s = Violate_mtx[idx, :-1]
                model.addConstr(z >= gp.quicksum(s[j] * x[j] 
                                                    for j in range(n-1)) 
                                                    + constant_g)

        # supermodular constraint
        for s in evaluated_rho.keys():
            (i_, x_) = eval(s)
            if i_ == i: # in pricing problem for node i
                 if eta_sol > evaluated_hl[s] + np.sum(evaluated_rho[s][j]*x_[j] for j in range(n-1))-self.err:
                   self.count_2 += 1
                   model.addConstr(eta <= evaluated_hl[s] + gp.quicksum(evaluated_rho[s][j]*x[j] for j in range(n-1)))

        self.time_1 = time.time()

        def cb(model, where):

            if where == GRB.Callback.MIPNODE:
                if (model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.status.OPTIMAL):

                # --------------Submodular Part Cutting Plane---------------------
                    xk = np.array(list(model.cbGetNodeRel(x).values()))
                    z_sol = model.cbGetNodeRel(z)
                    eta_sol = model.cbGetNodeRel(eta)
                    _, sk = self.g(xk)
                    if z_sol < np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g + self.err:
                        self.count_3 += 1
                        model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
                    
                        
            if where == GRB.Callback.MIPSOL: # an (integer) incumbent
                # ----------------------Submodular Part Cutting Plane-------------------
                xk = np.array(list(model.cbGetSolution(x).values()))
                z_sol = model.cbGetSolution(z)
                gk, sk = self.g(xk)
                if z_sol < np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g + self.err:
                    model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
                    self.count_4 += 1

                #-----------------Supermodular Part Cutting Plane---------------------
                xk_int = np.round(xk)
                eta_sol = model.cbGetSolution(eta)
                if eta_sol > hl(d, xk_int, i) + np.sum(rho(d, xk_int, i)[j]*xk_int[j] for j in range(n-1)) - self.err:
                    self.count_5 += 1
                    model.cbLazy(eta <= hl(d, xk_int, i) + gp.quicksum(rho(d, xk_int, i)[j]*x[j] for j in range(n-1)))
                # self.K[i] = np.vstack((self.K[i], np.insert(xk_int, i, 0)))
        model.optimize(cb)

        self.time_2 = time.time()

        xk = np.array([x[k].X for k in range(n-1)])
        # ensure integer (with feasibility tol)
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        sk = self.g(xk)[1]
        val1 = self.g(xk)[0] - self.h(xk)[0]
        val = model.ObjVal
        x = np.insert(xk, i, 0)

        self.K[i] = np.vstack((self.K[i], x))
        if self.data_type == 'C':
            pricing_obj = val * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
        else:
            pricing_obj = val * ndata - self.duals[i]


        if pricing_obj>1e-3:
            print(val1, val)
            print(xk)
            print(model.Status)
            print(x0, self.forb_edge, self.obl_edge)
            print('z', z.x)
            print('g(x0)+sl(x0)', np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g)
            print('g(xk)+sl(xk)', np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g)
            print('eta', eta.x)
            print('h(x0)+sl(x0)', hl(d, x0, i) + gp.quicksum(rho(d, x0, i)[j]*x0[j] for j in range(n-1)))
            print('h(xk)+sl(xk)', hl(d, xk, i) + gp.quicksum(rho(d, xk, i)[j]*xk[j] for j in range(n-1)))
            obj = self.g(x0)[0] - self.h(x0)[0]
            print('z-eta', z.x - eta.x)
            print('model obj', model.ObjVal)
            print('obj for x0', obj)
            print('pricing obj', pricing_obj)
            print('rc for x0', obj * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i])
            exit()
        
        print('Root node time ', self.time_1 - self.time_0)
        print('Callback time ', self.time_2 - self.time_1)
        print('Submodular previous evaluated ', self.count_1)
        print('Supermodular previous evaluated ', self.count_2)
        print('Submodular MIPNODE ', self.count_3)
        print('Submodular MIPSOL ', self.count_4)
        print('Supermodular MIPSOL ', self.count_5)

        return self.K, x, pricing_obj
        



        