import gurobipy as gp
from gurobipy import GRB
import numpy as np
import continuous_scores
import discrete_scores
import math


class MasterProblem:
    """
    Class to define and solve the Restricted Master Problem (RMP) in Column Generation.
    The RMP selects the best combination of parent sets (patterns) for each node to minimize total score,
    subject to structural constraints (acyclicity approximations via clusters) and branching constraints.
    """
    def __init__(self, data, K, C_set, regu_Lambda, save_path, node_fixed, obl_edge, forb_edge):
        """
        Initialize the Master Problem.

        Args:
            data: Data object containing dataset and metadata.
            K (dict): Dictionary of candidate parent sets (patterns) for each node. K[i] is a matrix where each row is a parent set.
            C_set (list): List of clusters (subsets of nodes) used for cycle elimination constraints.
            regu_Lambda (float): Regularization parameter.
            save_path (str): Path to save logs/outputs.
            node_fixed (dict or None): Constraints for fixing specific patterns (used in diving heuristic).
            obl_edge (dict): Obligatory edges {i: {j}} means j->i is required.
            forb_edge (dict): Forbidden edges {i: {j}} means j->i is forbidden.
        """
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
                # Calculate local score (BIC etc.)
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
        for i in range(n):
            var_list = []
            for j in range(len(self.K[i])):
                var = self.model.addVar(lb=0, vtype=GRB.CONTINUOUS, name=f'X{i}[{j}]')
                var_list.append(var)
            self.X.append(var_list)
        
        # edge variables x[i, j]: existence of edge j -> i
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

        # Define objective: Minimize total score
        total_cost = gp.quicksum(self.X[i][j] * cost_dic[i][j] 
                                 for i in range(n) for j in range(len(self.K[i])))
        self.model.setObjective(total_cost, GRB.MINIMIZE)

        # Define constraints
        # Convexity constraint: Sum of pattern probabilities for each node must be 1
        for i in range(n):
            self.model.addConstr(gp.quicksum(self.X[i][k] for k in range(len(self.K[i])))
                                  == 1, name=f'one[{i}]')

        # Cluster constraints: Prohibit cycles within defined clusters
        # If a cluster C has k nodes, the subgraph induced by C can have at most k-1 edges (if acyclic)
        # However, here the constraint is formulated differently, possibly based on specific cutting planes.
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

    def solve(self):
        """
        Solve the Master Problem.

        Returns:
            model: The optimized Gurobi model.
            X: The pattern variables.
            x: The edge variables.
        """
        d = self.data
        self.define_master_problem()
        self.model.optimize()
        return self.model, self.X, self.x

