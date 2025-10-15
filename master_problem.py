import gurobipy as gp
from gurobipy import GRB
import numpy as np
import continuous_scores
import discrete_scores
import math


class MasterProblem:
    def __init__(self, data, K, C_set, regu_Lambda, save_path, node_fixed, obl_edge, forb_edge):
        self.data = data
        self.data_type = data.data_type
        self.K = K
        self.C_set = C_set
        self.regu_Lambda = regu_Lambda
        self.save_path = save_path
        self.model = None
        self.X = None
        self.x = None
        self.sol_X = None
        self.node_fixed = node_fixed
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge

    def define_master_problem(self):
        n = self.data.n
        ndata = self.data.ndata
        if self.data_type=='C':
            cost = continuous_scores.cost
        else:
            cost = discrete_scores.cost

        # Calculate costs
        cost_dic = {}
        for i in range(n):
            k = self.K[i].shape[0] # number of candidate parent sets
            cost_dic[i] = []
            for j in range(k):
                J = np.where(self.K[i][j, :] == 1)[0]
                if self.data_type=='C':
                    cost_dic[i].append(cost(self.data, J, i) * ndata / 2 
                                       + (1 + np.log(2 * np.pi)) * ndata / 2 
                                       + self.regu_Lambda * len(J))
                else: # 'D'
                    cost_dic[i].append(cost(self.data, J, i) * ndata 
                                       + self.regu_Lambda*(self.data.arity[i]-1)
                                       *math.prod([self.data.arity[j] for j in J]))

        # Define model
        self.model = gp.Model('Master Problem')
        # self.model.Params.LogToConsole = 0
        # self.model.Params.LogFile = self.save_path
        self.model.Params.OutputFlag = 0
        self.model.Params.Threads = 1
        self.model.update()

        # Define variables
        # pattern choice variable
        self.X = [] # 2-dim array for variables
        for i in range(n):
            var_list = []
            for j in range(len(self.K[i])):
                var = self.model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f'X{i}[{j}]')
                var_list.append(var)
            self.X.append(var_list)
        # edge variables
        self.x = self.model.addVars(range(n), range(n), lb=0, ub=1, vtype=GRB.CONTINUOUS, name="x")

        if self.node_fixed is not None:
        # For diving heuristic, add bound to node fixed
            for i in self.node_fixed.keys():
                j = np.where(self.node_fixed[i]==1)[0][0]
                self.X[i][j].lb = 1
        else:
            # For branch and price, add bound to fixed (obligate or forbid) edge
            for i in self.obl_edge.keys():
                for j in self.obl_edge[i]:
                    self.x[i,j].lb = 1
            for i in self.forb_edge.keys():
                for j in self.forb_edge[i]:
                    self.x[i,j].ub = 0

        # Define objective
        total_cost = gp.quicksum(self.X[i][j] * cost_dic[i][j] 
                                 for i in range(n) for j in range(len(self.K[i])))
        self.model.setObjective(total_cost, GRB.MINIMIZE)

        # Define constraints
        # one constraint
        for i in range(n):
            self.model.addConstr(gp.quicksum(self.X[i][k] for k in range(len(self.K[i])))
                                  == 1, name=f'one[{i}]')

        # cluster constraint
        for C_index in range(len(self.C_set)):
            C = self.C_set[C_index]
            cluster = gp.quicksum(self.X[i][k] for i in C 
                                  for k in range(len(self.K[i])) 
                                  if len([v for v in np.where(self.K[i][k, :] > 0.5)[0] 
                                          if v in C]) != 0)
            self.model.addConstr(-cluster >= 1 - len(C), name=f'cluster[{C_index}]')

        # relationship between pattern choice variable XiJ and edge variable xij
        for i in range(n):
            for j in range(n):
                contain_j = []
                for k in range(len(self.K[i])):
                    if self.K[i][k, j] > 0.5:
                        contain_j.append(k)
                self.model.addConstr(self.x[i, j] == 
                                     gp.quicksum([self.X[i][k] for k in contain_j]), name=f'edge[{i}, {j}]')

    def solve(self):
        d = self.data
        self.define_master_problem()
        self.model.optimize()
        return self.model, self.X, self.x

