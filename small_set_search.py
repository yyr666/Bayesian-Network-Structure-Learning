import numpy as np
from itertools import combinations

import continuous_scores
import discrete_scores


class SmallSetSearchSolver:
    """Enumerate small parent sets, including obligatory parents, for pricing."""

    def __init__(self, bp, i, duals, obl_edge, forb_edge):

        self.bp = bp
        self.data = bp.data
        self.K = bp.K
        self.i = i
        self.duals = duals
        self.C_set = bp.C_set
        self.regu_Lambda = bp.regu_Lambda
        self.obl_edge = obl_edge
        self.forb_edge = forb_edge
        self.epsilon = bp.epsilon
        self.max_parent_set_size = getattr(bp, 'small_parent_set', 3)
        # self.log_reduced_cost = log_reduced_cost

    # Append each qualifying small family to K[i] and return an addition flag and
    # the lowest reduced cost examined (zero for an empty search). The caller removes duplicates.
    def solve(self):
        n = self.data.n
        i = self.i
        lambda_c = self.duals[n : n + len(self.C_set)]
        lambda_Xx = np.array(self.duals[n + len(self.C_set) :]).reshape(n, n)

        obl = self.obl_edge.get(i, [])
        forb = self.forb_edge.get(i, [])
        new_column_found = False
        best_rc = float("inf")

        if len(obl) > self.max_parent_set_size:
            return new_column_found, 0.0

        candidates = [p for p in range(n) if p != i and p not in obl and p not in forb]
        # Only optional parents are enumerated. Required parents already occupy len(obl) of the available slots.
        for r in range(self.max_parent_set_size + 1 - len(obl)):
            if self.bp is not None:
                self.bp.check_time_limit()
            for extension in combinations(candidates, r):
                if self.bp is not None:
                    self.bp.check_time_limit()
                J = sorted(list(obl) + list(extension))

                # Charge a cluster dual once when both child i and at least one parent in J belong to that cluster.
                val_penalty = 0
                if self.data.data_type == "C":
                    for c_idx, C in enumerate(self.C_set):
                        if i in C and any(j in C for j in J):
                            val_penalty += lambda_c[c_idx] * 2 / self.data.ndata
                    val_penalty += self.regu_Lambda * len(J) * 2 / self.data.ndata
                    for j in J:
                        val_penalty += lambda_Xx[i, j] * 2 / self.data.ndata

                    cost_val = continuous_scores.cost(self.data, np.array(J), i)
                    rc = (
                        (cost_val + val_penalty) * self.data.ndata / 2
                        + (np.log(2 * np.pi) + 1) * self.data.ndata / 2
                        - self.duals[i]
                    )
                else:
                    for c_idx, C in enumerate(self.C_set):
                        if i in C and any(j in C for j in J):
                            val_penalty += lambda_c[c_idx] / self.data.ndata
                    val_penalty += (
                        self.regu_Lambda
                        * (self.data.arity[i] - 1)
                        * np.prod([self.data.arity[j] for j in J])
                        / self.data.ndata
                    )
                    for j in J:
                        val_penalty += lambda_Xx[i, j] / self.data.ndata

                    cost_val = discrete_scores.cost(self.data, np.array(J), i)
                    rc = (cost_val + val_penalty) * self.data.ndata - self.duals[i]

                # if self.log_reduced_cost is not None:
                #     self.log_reduced_cost(i, rc, "smallset")
                best_rc = min(best_rc, rc)

                if rc < -self.epsilon:
                    new_pat = np.zeros(n)
                    new_pat[J] = 1
                    self.K[i] = np.vstack((self.K[i], new_pat))
                    new_column_found = True

        if best_rc == float("inf"):
            best_rc = 0.0
        return new_column_found, best_rc
