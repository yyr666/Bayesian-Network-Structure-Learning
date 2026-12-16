import gurobipy as gp
from gurobipy import GRB
import numpy as np
import continuous_scores
import discrete_scores
import math


# Build the restricted master for one search node. Its LP supplies pricing duals,
# and its binary version searches the current family pool for an incumbent.
class MasterProblem:


    def __init__(self, bp, node_fixed, node, integer=False):
        
        self.data = bp.data
        self.data_type = bp.data.data_type
        self.K = bp.K
        self.C_set = bp.C_set
        self.regu_Lambda = bp.regu_Lambda
        self.save_path = bp.save_path_2
        self.model = None
        self.X = None
        self.x = None
        self.sol_X = None
        self.node_fixed = node_fixed # for diving heuristic
        self.obl_edge = node.obligatory_parent
        self.forb_edge = node.forbid_parent
        self.integer = integer

    def define_master_problem(self):
        """
        Construct the Gurobi model for the Master Problem.
        """
        n = self.data.n
        ndata = self.data.ndata
        if self.data_type=='C':
            cost = continuous_scores.cost
        else:
            cost = discrete_scores.cost

        # Calculate costs for each candidate parent set
        cost_dic = {}
        for i in range(n):
            k = self.K[i].shape[0] # number of candidate parent sets
            cost_dic[i] = []
            for j in range(k):
                J = np.where(self.K[i][j, :] == 1)[0]
                # For node i, the BIC penalty counts |J| slopes or (arity[i] - 1) * prod(arity[j] for j in J) parameters.
                if self.data_type=='C':
                    cost_dic[i].append(cost(self.data, J, i) * ndata / 2 
                                       + (1 + np.log(2 * np.pi)) * ndata / 2 
                                       + self.regu_Lambda * len(J))
                else: # 'D'
                    cost_dic[i].append(cost(self.data, J, i) * ndata 
                                       + self.regu_Lambda*(self.data.arity[i]-1)
                                       *math.prod([self.data.arity[j] for j in J]))

        # Define Gurobi model
        self.model = gp.Model('Master Problem')
        # self.model.Params.LogToConsole = 0
        # self.model.Params.LogFile = self.save_path
        self.model.Params.OutputFlag = 0
        self.model.Params.Threads = 1
        self.model.update()

        # Define variables
        # pattern choice variable X[i][j]: fraction of choosing j-th parent set for node i
        self.X = [] # 2-dim array for variables
        vtype = GRB.BINARY if self.integer else GRB.CONTINUOUS
        for i in range(n):
            var_list = []
            for j in range(len(self.K[i])):
                var = self.model.addVar(lb=0, vtype=vtype, name=f'X{i}[{j}]')
                var_list.append(var)
            self.X.append(var_list)
        
        # edge variables x[i, j]: existence of edge j -> i
        self.x = self.model.addVars(range(n), range(n), lb=0, ub=1, vtype=vtype, name="x")

        if self.node_fixed is not None:
            # A dive fixes an entire family X[i][k]. Tree branches fix individual edges x[i,j] below.
            for i in self.node_fixed.keys():
                j = np.where(self.node_fixed[i]==1)[0][0]
                self.X[i][j].lb = 1
        # else:
        # For branch and price, add bound to fixed (obligate or forbid) edge
        for i in self.obl_edge.keys():
            for j in self.obl_edge[i]:
                self.x[i,j].lb = 1
        for i in self.forb_edge.keys():
            for j in self.forb_edge[i]:
                self.x[i,j].ub = 0

        # Minimize the sum of local family costs weighted by X. The runner converts this objective to reported BIC.
        total_cost = gp.quicksum(self.X[i][j] * cost_dic[i][j] 
                                 for i in range(n) for j in range(len(self.K[i])))
        self.model.setObjective(total_cost, GRB.MINIMIZE)

        # Pricing reads duals in the same order as these rows: convexity, clusters, then edge links.
        # Convexity constraint: Sum of pattern probabilities for each node must be 1
        for i in range(n):
            self.model.addConstr(gp.quicksum(self.X[i][k] for k in range(len(self.K[i])))
                                  == 1, name=f'one[{i}]')

        # Cluster constraints: Prohibit cycles within defined clusters
        # At least one member of C must choose a parent set disjoint from C.
        # Each chosen family contributes at most once, even if it has several parents in C.
        for C_index in range(len(self.C_set)):
            C = self.C_set[C_index]
            cluster = gp.quicksum(self.X[i][k] for i in C 
                                  for k in range(len(self.K[i])) 
                                  if len([v for v in np.where(self.K[i][k, :] > 0.5)[0] 
                                          if v in C]) != 0)
            self.model.addConstr(-cluster >= 1 - len(C), name=f'cluster[{C_index}]')

        # Relationship between pattern choice variable XiJ and edge variable xij
        # x_ij = Sum(X_ik) for all patterns k of node i that contain parent j
        for i in range(n):
            for j in range(n):
                contain_j = []
                for k in range(len(self.K[i])):
                    if self.K[i][k, j] > 0.5:
                        contain_j.append(k)
                self.model.addConstr(self.x[i, j] == 
                                     gp.quicksum([self.X[i][k] for k in contain_j]), name=f'edge[{i}, {j}]')

    def solve(self, callback=None, time_limit=None):
        """
        Solve the Master Problem.

        Returns:
            model: The optimized Gurobi model.
            X: The pattern variables.
            x: The edge variables.
        """
        d = self.data
        if self.model is None or self.X is None or self.x is None:
            self.define_master_problem()
        if time_limit is not None:
            self.model.Params.TimeLimit = max(1e-3, time_limit)
        if callback is None:
            self.model.optimize()
        else:
            self.model.optimize(callback)
        return self.model, self.X, self.x

