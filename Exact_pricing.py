import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB
import continuous_scores
import discrete_scores

class ExactPricingSolver:
    def __init__(self, data, data_type, K, i, init_pattern, duals, C_set, maxit, err, regu_Lambda, evaluated_permutation):
        self.data = data
        self.data_type = data_type
        self.K = K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = C_set
        self.regu_Lambda = regu_Lambda
        self.maxit = maxit
        self.err = err
        self.save_path = "/home/yryang/Bayesian_Network/my_bn/Result/"
        self.evaluated_permutation = evaluated_permutation[i]

    def g(self, x):
        n = self.data.n
        if self.data_type=='C':
            return continuous_scores.g(self.data, x, self.i, self.C_set, self.duals[n:], self.regu_Lambda)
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
        global best_func_value

        d = self.data
        n = d.n
        ndata = d.ndata
        i = self.i
        lambda_c = self.duals[n:]
        if self.data_type=='C':
            constant_g = np.log(np.var(d.data[:,i]))
            hl = continuous_scores.h_linear
            rho = continuous_scores.rho
            quick_subgrad_1 = continuous_scores.quick_subgrad_1
            quick_subgrad_2 = continuous_scores.quick_subgrad_2
        else:
            constant_g = discrete_scores.entropy_dict[str([i])]
            hl = discrete_scores.h_linear
            rho = discrete_scores.rho
            quick_subgrad_1 = discrete_scores.quick_subgrad_1
            quick_subgrad_2 = discrete_scores.quick_subgrad_2

        if len(self.K[i])<50: # can tune this to control #candidates
            xk = np.random.rand(n)
        else:
            xk = self.init_pattern
        xk = np.delete(xk, i) # n-1 dim

        # initialize Gurobi model
        model = Model()
        model.Params.LogToConsole = 0
        # model.Params.LogFile = self.save_path
        model.Params.Threads = 1
        model.update()

        x = model.addVars(n-1,lb=0, ub=1, name="x", vtype=GRB.BINARY) # integer variable
        z = model.addVar(name="z",vtype=GRB.CONTINUOUS) # for submodular part
        eta = model.addVar(name='eta',vtype=GRB.CONTINUOUS) # for supermodular part

        z.setAttr('lb',-GRB.INFINITY)
        z.setAttr('ub', GRB.INFINITY)
        eta.setAttr('lb',-GRB.INFINITY)
        eta.setAttr('ub', GRB.INFINITY)

        model.setObjective(z - eta, GRB.MINIMIZE)

        # add initial constraint to prevent unbounded solution
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        _, sk = self.g(xk)

        sl = self.linear_subgrad()
        model.addConstr(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)

        model.addConstr(eta <= hl(d, xk, i)[0] + gp.quicksum(rho(d, xk, i, j)*x[j] for j in range(n-1)))

        best_func_value = 0

        for sigma_str in self.evaluated_permutation:
            sigma = np.asarray(eval(sigma_str))
            if self.data_type=='C':
                s1 = quick_subgrad_1(d, i, sigma, self.regu_Lambda)
            else:
                s1 = quick_subgrad_1(d, i, sigma)
            s2 = quick_subgrad_2(d, i, sigma, self.C_set, lambda_c)
            s = s1+s2
            model.addConstr(z >= gp.quicksum((s[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
        # print('*')


        def cb(model, where):
            global best_func_value
            if where == GRB.Callback.MIPNODE:
                # check whether skip the infeasible solution
                # if model.cbGet(GRB.Callback.MIPNODE_NODCNT)%20==0:
                if model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.status.OPTIMAL:
                # print(status)
                    xk = np.array(list(model.cbGetNodeRel(x).values()))
                    sigma = str(np.argsort(-xk).tolist())
                    if sigma not in self.evaluated_permutation: # no cutting plane for the current piece
                        # print(xk)
                        gk, sk = self.g(xk)
                        # violation check
                        if gk < np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g - self.err:
                            model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
                        self.evaluated_permutation.append(sigma)

            if where == GRB.Callback.MIPSOL:
                xk = np.array(list(model.cbGetSolution(x).values()))
                gk, sk = self.g(xk)
                # if i==3:
                #     print(xk, gk, np.sum((sk[j]) * xk[j] for j in range(n-1)) + constant_g)
                if gk < np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g - self.err:
                    model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)

                # ensure integer
                x_int = np.zeros(n-1)
                x_int[np.where(xk > 0.5)] = 1
                x_int[np.where(xk <=0.5)] = 0
                # if np.sum(x_int-xk)<1e-3: # currently an integer MIPsol
                model.cbLazy(eta <= hl(d, xk, i)[0] + gp.quicksum(rho(d, xk, i, j)*x[j] for j in range(n-1)))

                cp_value = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                current_value = self.g(xk)[0] - self.h(xk)[0]
                best_func_value = min(best_func_value, current_value)
                # print(cp_value, best_func_value)
                # print(xk)
                # suboptimal for using terminate
                # if abs(cp_value-best_func_value)<self.err:
                    # model.terminate()
                
        model.Params.lazyConstraints = 1
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        model.update()
        model.optimize(cb)
        xk = np.array([x[k].X for k in range(n-1)])
        val = self.g(xk)[0] - self.h(xk)[0]
        # val = model.ObjVal
        z_val = z.x
        eta_val = eta.x
        # print(z_val-np.dot(sl.T,xk), eta_val-np.dot(sl.T,xk))
        # print(g(d, xk, i, self.C_set, lambda_c, self.regu_Lambda)[0], h(d, xk, i)[0])
        # print(xk)
        x = np.insert(xk, i, 0)
        self.K[i] = np.vstack((self.K[i], x))
        if self.data_type == 'C':
            pricing_obj = val * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
        else:
            pricing_obj = val * ndata - self.duals[i]
        # print(x)

        return self.K, x, pricing_obj, self.evaluated_permutation
        



        