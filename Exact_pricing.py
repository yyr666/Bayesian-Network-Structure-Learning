import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB
import continuous_scores
import discrete_scores
import time

class ExactPricingSolver:
    def __init__(self, data, K, i, init_pattern, duals, C_set, maxit, err, regu_Lambda, obl_edge, forb_edge):
        self.data = data
        self.data_type = data.data_type
        self.K = K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = C_set
        self.regu_Lambda = regu_Lambda
        self.maxit = maxit
        self.err = err
        self.save_path = "/home/yryang/Bayesian_Network/my_bn/Result/Exact_pricing_log.txt"
        self.evaluation_time = 0
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge
        self.evaluated_time = 0
        self.evaluated_permutation = []
        self.epsilon = 1e-6

    def g(self, x):
        n = self.data.n
        if self.data_type=='C':
            return continuous_scores.g(self.data, x, self.i, self.C_set, self.duals[n:n+len(self.C_set)], self.duals[n+len(self.C_set):], self.regu_Lambda)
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
        # for testing
        x0 = self.init_pattern
        x0 = np.delete(x0, i)

        if self.data_type=='C':
            constant_g = np.log(np.var(d.data[:,i]))
            hl = continuous_scores.h_linear
            rho = continuous_scores.rho
            
        else:
            constant_g = discrete_scores.entropy_dict[str([i])]
            hl = discrete_scores.h_linear
            rho = discrete_scores.rho
            
        if len(self.K[i])<50: # can tune this to control #candidates
            xk = np.random.rand(n)
        else:
            xk = self.init_pattern
    
        if self.obl_edge is not None and i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                xk[j] = 1
        if self.forb_edge is not None and i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
               xk[j] = 0
        xk = np.delete(xk, i) # n-1 dim

        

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

        # if i==1:
        #     for j in range(n-1):
        #         x[j].ub = 0

        # add initial constraint to prevent unbounded solution
        sl = self.linear_subgrad()
        # if i==1:
        #     print(sl)
        #     exit()

        _, sk = self.g(xk)
        model.addConstr(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        model.addConstr(eta <= hl(d, xk, i)[0] + gp.quicksum(rho(d, xk, i, j)*x[j] for j in range(n-1)))
        xk = ((sk+sl) < 0) * 1
        _, sk = self.g(xk)
        model.addConstr(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
        xk[np.where(xk > 0.5)] = 1
        xk[np.where(xk <=0.5)] = 0
        model.addConstr(eta <= hl(d, xk, i)[0] + gp.quicksum(rho(d, xk, i, j)*x[j] for j in range(n-1)))
    

        # cutting planes as lazy constraints
        def cb(model, where):
            if where == GRB.Callback.MIPNODE:
                # what if MIPNODE infeasible
                # if model.cbGet(GRB.Callback.MIPNODE_NODCNT)%20==0:
                if (model.cbGet(GRB.Callback.MIPNODE_STATUS) == GRB.status.OPTIMAL):
                # Add cutting plane for the submodular term
                    xk = np.array(list(model.cbGetNodeRel(x).values()))
                    z_sol = model.cbGetNodeRel(z)
                    z0 = self.g(x0)[0]+np.dot(sl,x0)
        
                    sigma = str(np.argsort(-xk).tolist())
                    if sigma not in self.evaluated_permutation: # no cutting plane for the current piece
                        # print(xk)
                        gk, sk = self.g(xk)
                        # violation check
                        # if abs(z_sol-z0)<1e-3:
                        #     if z0 < np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g:
                        #         print(z0)
                        #         print(np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g)
                        #         print('That is it')
                        #         exit()
                        # if z_sol < np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g - self.err:
                        if z0 < np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g - self.err:
                            print(z0)
                            print(np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g)
                            print('Invalid 1')
                        #     exit()
                        model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
                        # model.cbLazy(z >= np.dot(sl, xk) + gp.quicksum((sk[j]) * x[j] for j in range(n-1)) + constant_g)
                        self.evaluated_permutation.append(sigma)

            if where == GRB.Callback.MIPSOL: # an (integer) incumbent
                # Add cutting plane for the submodular term
                xk = np.array(list(model.cbGetSolution(x).values()))
                z_sol = model.cbGetSolution(z)
                z0 = self.g(x0)[0]+np.dot(sl,x0)
                gk, sk = self.g(xk)
                # check violation
                # if z_sol < np.sum(sk[j] * xk[j] for j in range(n-1)) + constant_g - self.err:
                if z0 < np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g - self.err:
                    print(z0)
                    print(np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g)
                    print('Invalid 2')
                #     exit()
                model.cbLazy(z >= gp.quicksum((sk[j]+sl[j]) * x[j] for j in range(n-1)) + constant_g)
                # Add cutting plane for the supermodular term
                # hk, yk = self.h(xk)
                # if hk > hl(d, xk, i)[0] + np.sum(rho(d, xk, i, j)*xk[j] for j in range(n-1)):
                xk_int = np.round(xk)
                eta0 = self.h(x0)[0]+np.dot(sl,x0)
                if eta0 > hl(d, xk, i)[0] + np.sum(rho(d, xk, i, j)*x0[j] for j in range(n-1)) + self.err:
                    print(eta0)
                    print(hl(d, xk, i)[0] + np.sum(rho(d, xk, i, j)*x0[j] for j in range(n-1)))
                    print('Invalid 3')
                #     exit()
                # if np.all((xk_int-xk)<self.epsilon):
                eta_sol = model.cbGetSolution(eta)
                # if eta_sol > hl(d, xk_int, i)[0] + np.sum(rho(d, xk_int, i, j)*xk_int[j] for j in range(n-1)) + self.err:
                model.cbLazy(eta <= hl(d, xk_int, i)[0] + gp.quicksum(rho(d, xk_int, i, j)*x[j] for j in range(n-1)))
                
        model.optimize(cb)

        xk = np.array([x[k].X for k in range(n-1)])
        sk = self.g(xk)[1]
        val = self.g(xk)[0] - self.h(xk)[0]
        x = np.insert(xk, i, 0)

        self.K[i] = np.vstack((self.K[i], x))
        if self.data_type == 'C':
            pricing_obj = val * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
        else:
            pricing_obj = val * ndata - self.duals[i]

        # if i==1:
        #     print(model.ObjVal)
        #     exit()

        if pricing_obj>1e-2:
            print(model.Status)
            print(x0, self.forb_edge, self.obl_edge)
            print('z', z.x)
            print('g(x0)+sl(x0)', np.sum((sk[j]+sl[j]) * x0[j] for j in range(n-1)) + constant_g)
            print('g(xk)+sl(xk)', np.sum((sk[j]+sl[j]) * xk[j] for j in range(n-1)) + constant_g)
            print('eta', eta.x)
            print('h(x0)+sl(x0)', hl(d, x0, i)[0] + gp.quicksum(rho(d, x0, i, j)*x0[j] for j in range(n-1)))
            print('h(xk)+sl(xk)', hl(d, xk, i)[0] + gp.quicksum(rho(d, xk, i, j)*xk[j] for j in range(n-1)))
            obj = self.g(x0)[0] - self.h(x0)[0]
            print('z-eta', z.x - eta.x)
            print('model obj', model.ObjVal)
            print('obj for x0', obj)
            print('pricing obj', pricing_obj)
            print('rc for x0', obj * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i])
            # exit()

        return self.K, x, pricing_obj, self.evaluation_time
        



        