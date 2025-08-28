import numpy as np
import discrete_scores
import time

class SupSubSolver:
    def __init__(self, data, data_type, K, i, init_pattern, duals, C_set, regu_Lambda,evaluated_permutation):
        self.d = data
        self.n = self.d.n
        self.data_type = data_type
        self.K = K
        self.i = i
        self.init_pattern = init_pattern
        self.duals = duals
        self.C_set = C_set
        # self.maxit1 = maxit1
        # self.maxit2 = maxit2
        # self.err1 = err1
        # self.err2 = err2
        self.regu_Lambda = regu_Lambda
        self.evaluation_time = 0
        self.prune_dict = {} # to avoid repeat calculating cost in prune()
        self.evaluated_permutation = evaluated_permutation[i]

    def pricing_supsub(self, K, d, i, duals, C_set, regu_Lambda):
        n = d.n
        if d.data_type == 'D':
            self.G = discrete_scores.G
            self.H = discrete_scores.H
        lambda_c = duals[n:]
        
        # J = np.where(init_pattern>0.5)[0]

        def Gm(J, Jx): # modular upper bound for G(J) at set Jx
            G_empt = self.G(d, [], i, C_set, lambda_c)
            GJx = self.G(d, Jx, i, C_set, lambda_c)
            val = GJx
            for j in Jx:
                Jx_j = Jx.copy()
                Jx_j.remove(j)
                if j not in J:
                    val -= GJx
                    val += self.G(d, J, i, C_set, lambda_c)
            for j in J:
                if j not in Jx:
                    val += self.G(d, [j], i, C_set, lambda_c)
                    val -= G_empt
            return val
        
        def Gm2(J, Jx): # another upper bound for G(J) at set Jx
            V = list(range(n))
            V.remove(i)
            G_full = self.G(d, V, i, C_set, lambda_c)
            GJx = self.G(d, Jx, i, C_set, lambda_c)
            val = GJx
            for j in Jx:
                V_j = V.copy()
                V_j.remove(j)
                if j not in J:
                    val -= G_full
                    val += self.G(d, V_j, i, C_set, lambda_c)
            for j in J:
                Jx_j = Jx.copy()
                Jx_j.append(j)
                if j not in Jx:
                    val += self.G(d, Jx_j, i, C_set, lambda_c)
                    val -= GJx
            return val
        
        def Hm(J):
            return self.H(d, J, i, regu_Lambda)
        
        # use greedy alg to minimize Gm - H
        candidate_J = list(range(n)) # start from full set
        candidate_J.remove(i)

        # Jx = np.where(self.init_pattern>0.5)[0].tolist()

        while True:
            best_delta = 0
            best_j = None
            time1 = time.time()
            candidate_value = min(Gm(candidate_J, candidate_J), Gm2(candidate_J, candidate_J)) - Hm(candidate_J)
            time2 = time.time()
            self.evaluation_time += time2 - time1

            for j in candidate_J:
                trial_J = candidate_J.copy()
                trial_J.remove(j)
                time1 = time.time()
                trial_value = min(Gm(trial_J, candidate_J), Gm2(trial_J, candidate_J)) - Hm(trial_J)
                time2 = time.time()
                self.evaluation_time += time2 - time1
                delta = trial_value - candidate_value

                if delta < best_delta: # for minimization problem
                    best_delta = delta
                    best_j = j

            if best_j is not None:
                candidate_J.remove(best_j)
            else:
                break

        return candidate_J
    
    def solve(self):
        n = self.d.n
        ndata = self.d.ndata
        J = self.pricing_supsub(self.K, self.d, self.i, self.duals, self.C_set, self.regu_Lambda)
        pattern = np.zeros(n)
        pattern[J] = 1
        self.K[self.i] = np.vstack((self.K[self.i], pattern))
        obj = (self.G(self.d, J, self.i, self.C_set, self.duals[n:])-self.H(self.d, J, self.i, self.regu_Lambda))*ndata - self.duals[self.i]
        # print(J, obj)
        return self.K, pattern, obj, self.evaluation_time, self.evaluated_permutation