import numpy as np
import gurobipy as gp
from gurobipy import Model, GRB
import continuous_scores
import discrete_scores
import time
import math

# Heuristically minimize g(x) - h(x) for one child. Pricing coordinates index
# the possible parents in data-column order with the child itself omitted.
class DCASolver:
    def __init__(self, bp, i, init_pattern, duals, obl_edge, forb_edge):
        self.bp = bp
        self.data = bp.data
        self.data_type = self.data.data_type
        self.K = bp.K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = bp.C_set
        self.maxit = bp.maxit
        self.err1 = bp.epsilon
        self.err2 = bp.epsilon2
        self.regu_Lambda = bp.regu_Lambda
        self.evaluation_time = 0
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge


    def g(self, x):
        n = self.data.n
        if self.data_type=='C':
            return continuous_scores.g(self.data, x, self.i, self.C_set, self.duals[n:n+len(self.C_set)], self.duals[n+len(self.C_set):], self.regu_Lambda)
        else: #'D'
            return discrete_scores.g(self.data, x, self.i, self.C_set, self.duals[n:n+len(self.C_set)], self.duals[n+len(self.C_set):])
        
    def h(self, x):
        if self.data_type=='C':
            return continuous_scores.h(self.data, x, self.i)
        else: #'D'
            return discrete_scores.h(self.data, x, self.i, self.regu_Lambda)

    # Return the latest relaxed solution and (model, x, z). The next outer iteration reuses
    # the accumulated cuts for g after the linearization of h changes.
    def convex_program(self, y, x, reserved_data):
        d = self.data
        n = d.n
        i = self.i
        
        if self.data_type=='C':
            constant_g = np.log(np.var(d.data[:,i]))
        else:
            constant_g = discrete_scores.entropy_dict[str([i])]

        x1 = x  # warm-start
        iter = 0
        time1 = time.time()
        _, s1 = self.g(x1)
        x2 = (s1 < 0) * 1
        _, s2 = self.g(x2)
        time2 = time.time()
        self.evaluation_time += time2 - time1

        if reserved_data is None:

            # Initialize Gurobi model
            model = Model()
            # model.Params.LogToConsole = 0
            # model.Params.LogFile = ''
            model.Params.OutputFlag = 0
            model.Params.Threads = 1
            model.update()
            
            x = model.addVars(n-1,lb=0, ub=1, name="x")
            z = model.addVar(name="z")
            
            z.setAttr('lb',-GRB.INFINITY)
            z.setAttr('ub', GRB.INFINITY)  # Set last variable's upper bound to infinity

            if self.obl_edge is not None and i in self.obl_edge.keys():
                for j in self.obl_edge[i]:
                    if j > i:
                        x[j-1].lb = 1
                    else:
                        x[j].lb = 1
            if self.forb_edge is not None and i in self.forb_edge.keys():
                for j in self.forb_edge[i]:
                    if j > i:
                        x[j-1].ub = 0
                    if j < i:
                        x[j].ub = 0

            # Add initial constraints
            model.addConstr(z >= gp.quicksum(s1[k] * x[k] for k in range(n-1)) + constant_g)
            model.addConstr(z >= gp.quicksum(s2[k] * x[k] for k in range(n-1)) + constant_g)
            

        else:
            model, x, z = reserved_data

        # With y in the subgradient of h at the current point, minimize the cutting-plane model of g(x) - y @ x.
        model.setObjective(z - gp.quicksum(y[k] * x[k] for k in range(n-1)), GRB.MINIMIZE)

        # These bounds measure the accuracy of this inner convex solve, independent of the tree's UB and LB.
        UB = np.inf
        while iter < self.maxit:
            self.bp.check_time_limit()
            model.Params.TimeLimit = self.bp.remaining_time()
            model.Params.Threads = 1
            model.update()
            model.optimize()
            if model.status == GRB.TIME_LIMIT:
                raise TimeoutError("DCA inner optimization reached time limit")
            if model.status != GRB.OPTIMAL:
                raise RuntimeError("Optimization failed")

            LB = model.objVal  # Lower bound as optimal value
            x_new = np.array([x[k].x for k in range(n-1)])  # Get optimal solution for x
            # self.evaluated_permutation.append(str(np.argsort(-x_new).tolist())) # save for exact pricing
            time1 = time.time()
            g_new, s_new = self.g(x_new)
            time2 = time.time()
            self.evaluation_time += time2 - time1
            UB = min(UB, g_new - np.dot(x_new, y))  # Upper bound as true function value of x
            # print(LB, UB)
            if abs(UB - LB) < self.err2:
                return x_new, (model,x,z)

            # Add new constraint
            model.addConstr(z >= gp.quicksum(s_new[k] * x[k] for k in range(n-1)) + constant_g)

            iter += 1

        # print(iter)
        return x_new, (model,x,z)

    # Add improving rounded families to K[i]. Return the pool, the final full-length
    # parent indicator, its reduced cost and the time spent evaluating score functions.
    def solve(self):
        d = self.data
        n = d.n
        ndata = d.ndata
        i = self.i

        # if len(self.K[i])<50: # can tune this to control #candidates
        # Each pricing call draws a fresh starting point before applying the branch restrictions.
        x = np.random.rand(n)
            # print(x)
        # else:
            # x = self.init_pattern
        x = np.delete(x, i)
        if self.obl_edge is not None and i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                if j > i:
                    x[j-1] = 1
                else:
                    x[j] = 1
        if self.forb_edge is not None and i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
                if j > i:
                    x[j-1] = 0
                if j < i:
                    x[j] = 0

        iter = 0
        reserved_data = None
        while iter < self.maxit:
            self.bp.check_time_limit()
            # Step 1: Get a new permutation and calculate y (subgradient for h)
            time1 = time.time()
            _, y = self.h(x)
            time2 = time.time()
            self.evaluation_time += time2 - time1

            # Step 2: Fix y, solve for a better x through convex programming
            new_x, reserved_data = self.convex_program(y, x, reserved_data)
            # print(new_x)
            # add more patterns
            new_x[np.where(new_x > 0.5)] = 1
            new_x[np.where(new_x <=0.5)] = 0
            time1 = time.time()
            cost_x = self.g(new_x)[0] - self.h(new_x)[0]
            time2 = time.time()
            self.evaluation_time += time2 - time1
            
            val_g_xk = self.g(new_x)[0]
            val_h_xk = self.h(new_x)[0]
            if self.data_type=='C':
                rc_k = (val_g_xk-val_h_xk) * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
            else:
                rc_k = (val_g_xk - val_h_xk) * ndata - self.duals[i]
            if rc_k < -self.err1:
                self.K[i] = np.vstack((self.K[i], np.insert(new_x, i, 0)))

            time1 = time.time()
            if abs(self.g(x)[0] - self.h(x)[0] - cost_x) < self.err1:
                x = new_x
                time2 = time.time()
                self.evaluation_time += time2 - time1
                break

            x = new_x
            iter += 1

        # print('DCA converge to ', x)
        x[np.where(x > 0.5)] = 1
        x[np.where(x <= 0.5)] = 0
        time1 = time.time()
        cost_x = self.g(x)[0] - self.h(x)[0]
        # print(x)
        time2 = time.time()
        self.evaluation_time += time2 - time1
        # dual_for_Xx_constr = np.array([self.duals[n+len(self.C_set):]])
        # dual_for_Xx_constr = dual_for_Xx_constr.reshape((n, n))
        # print(dual_for_Xx_constr)
        if self.data_type=='C':
            obj_x = cost_x * ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
        else:
            obj_x = cost_x * ndata - self.duals[i]
        # obj_x = obj_x + np.sum(dual_for_Xx_constr[i,:])

        val_g_xk = self.g(x)[0]
        val_h_xk = self.h(x)[0]
        x = np.insert(x, i, 0)
        if self.data_type=='C':
            rc_k = (val_g_xk-val_h_xk)* ndata/2 + (np.log(2*np.pi) + 1) * ndata/2 - self.duals[i]
        else:
            rc_k = (val_g_xk-val_h_xk)* ndata - self.duals[i]
        if rc_k < -self.err1:
            self.K[i] = np.vstack((self.K[i], x))
        return self.K, x, obj_x, self.evaluation_time