import gurobipy as gp
from gurobipy import GRB

class SeparationProblem:
    def __init__(self, sol_X, K, C_set):
        self.sol_X = sol_X
        self.K = K
        self.C_set = C_set

    def define_separation_problem(self):
        """Define the separation problem."""
        n = len(self.sol_X)
        self.model = gp.Model('Separation Problem')
        self.model.Params.OutputFlag = 0
        self.model.Params.Threads = 1
        # self.model.setParam("LogFile", "./logs/gurobi.log")
        self.model.update()
        self.y = [self.model.addVars(len(self.K[i]), lb=0, ub=1, vtype=GRB.BINARY, name=f'y{i}') for i in range(n)]
        self.z = self.model.addVars(n, lb=0, ub=1, vtype=GRB.BINARY, name='Z')

        # For the cluster selected by z, y counts family weight with at least one parent inside the cluster.
        # Subtracting the cluster size makes an objective above -1 a violation.
        obj = gp.quicksum(self.y[i][j] * self.sol_X[i][j] for i in range(n) for j in range(len(self.K[i]))) - gp.quicksum(self.z[i] for i in range(n))
        self.model.setObjective(obj, GRB.MAXIMIZE)

        for i in range(n):
            for j in range(len(self.K[i])):
                self.model.addConstr(self.y[i][j] - self.z[i] <= 0)
                pattern = self.K[i][j, :]
                s = gp.quicksum(self.z[ii] * pattern[ii] for ii in range(n))
                self.model.addConstr(self.y[i][j] - s <= 0)

        self.model.addConstr(gp.quicksum(self.z[i] for i in range(n)) >= 2)
        # Require the membership vector z to differ from every stored cluster in at least one position.
        for existing_C in self.C_set:
            existing_C = set(existing_C)
            self.model.addConstr(
                gp.quicksum(1 - self.z[i] for i in existing_C)
                + gp.quicksum(self.z[i] for i in range(n) if i not in existing_C)
                >= 1
            )

        return self.model, self.z
    
    # Append at most one violated cluster per call. A False flag lets the row-generation loop stop.
    def solve(self, time_limit=None):
        n = len(self.sol_X)
        """Solve the separation problem."""
        separation_problem, z_var = self.define_separation_problem()
        if time_limit is not None:
            separation_problem.Params.TimeLimit = max(1e-3, time_limit)
        separation_problem.optimize()
        if separation_problem.status == GRB.TIME_LIMIT:
            raise TimeoutError("Separation problem reached time limit")
        if separation_problem.status == GRB.INFEASIBLE:
            self.have_cycle = False
            return self.have_cycle, self.C_set
        if separation_problem.status != GRB.OPTIMAL:
            raise RuntimeError("Optimization failed")

        if separation_problem.ObjVal <= -1 + 1e-7:
            self.have_cycle = False
            return self.have_cycle, self.C_set

        C = []
        for i in range(n):
            if z_var[i].X > 0.5:
                C.append(i)
        C = set(C)
        self.C_set.append(C)
        self.have_cycle = True
        return self.have_cycle, self.C_set
        
