import math
from pickle import TRUE

import numpy as np

import continuous_scores
import discrete_scores


class LocalSearchSolver:
    """One-step local pricing search from a random large parent set."""

    def __init__(self, bp, i, duals, obl_edge, forb_edge):
        self.bp = bp
        self.data = bp.data
        self.i = i
        self.duals = duals
        self.C_set = bp.C_set
        self.regu_Lambda = bp.regu_Lambda
        self.obl = set(obl_edge.get(i, [])) if obl_edge is not None else set()
        self.forb = set(forb_edge.get(i, [])) if forb_edge is not None else set()
        self.epsilon = bp.epsilon
        self.min_large_parent_set_size = getattr(bp, 'small_parent_set', 3) + 1

    def _allowed_parents(self):
        return [
            p for p in range(self.data.n)
            if p != self.i and (p not in self.forb or p in self.obl)
        ]

    def _random_seed(self):
        allowed = self._allowed_parents()
        max_size = len(allowed)
        min_size = max(self.min_large_parent_set_size, len(self.obl))
        if max_size < min_size:
            return None

        seed_size = np.random.randint(min_size, max_size + 1)
        optional = [p for p in allowed if p not in self.obl]
        extra_size = seed_size - len(self.obl)
        extra = np.random.choice(optional, size=extra_size, replace=False) if extra_size else []

        pattern = np.zeros(self.data.n)
        pattern[list(self.obl)] = 1
        pattern[list(extra)] = 1
        pattern[self.i] = 0
        return pattern

    # Start with the local family cost, subtract the child's convexity dual, then add
    # the duals for its selected edges and for clusters hit by both this child and a parent.
    def _reduced_cost(self, pattern):
        n = self.data.n
        ndata = self.data.ndata
        J = np.where(pattern > 0.5)[0]
        lambda_c = self.duals[n:n + len(self.C_set)]
        lambda_Xx = np.array(self.duals[n + len(self.C_set):]).reshape(n, n)

        if self.data.data_type == "C":
            penalty = self.regu_Lambda * len(J) * 2 / ndata
            penalty += sum(lambda_Xx[self.i, j] * 2 / ndata for j in J)
            for c_idx, C in enumerate(self.C_set):
                if self.i in C and any(j in C for j in J):
                    penalty += lambda_c[c_idx] * 2 / ndata

            cost_val = continuous_scores.cost(self.data, np.array(J), self.i)
            return (
                (cost_val + penalty) * ndata / 2
                + (np.log(2 * np.pi) + 1) * ndata / 2
                - self.duals[self.i]
            )

        penalty = (
            self.regu_Lambda
            * (self.data.arity[self.i] - 1)
            * math.prod([self.data.arity[j] for j in J])
            / ndata
        )
        penalty += sum(lambda_Xx[self.i, j] / ndata for j in J)
        for c_idx, C in enumerate(self.C_set):
            if self.i in C and any(j in C for j in J):
                penalty += lambda_c[c_idx] / ndata

        cost_val = discrete_scores.cost(self.data, np.array(J), self.i)
        return (cost_val + penalty) * ndata - self.duals[self.i]

    # Generate single-parent additions, removals and swaps while keeping every required parent.
    def _neighbours(self, seed):
        allowed = set(self._allowed_parents())
        present = set(np.where(seed > 0.5)[0])
        absent = allowed - present
        removable = present - self.obl

        for p in absent:
            nb = seed.copy()
            nb[p] = 1
            yield nb

        for p in removable:
            nb = seed.copy()
            nb[p] = 0
            yield nb

        for p_out in removable:
            for p_in in absent:
                nb = seed.copy()
                nb[p_out] = 0
                nb[p_in] = 1
                yield nb

    # Test one neighborhood of a random seed. Return whether a new family was appended
    # and the lowest reduced cost among those additions (zero if there were none).
    def solve(self):
        seed = self._random_seed()
        if seed is None:
            return False, 0.0

        existing = {tuple(row.astype(int).tolist()) for row in self.bp.K[self.i]}
        best_added_rc = 0.0
        new_column_found = False

        for pattern in self._neighbours(seed):
            self.bp.check_time_limit()
            rc = self._reduced_cost(pattern)
            key = tuple(pattern.astype(int).tolist())
            if rc < -self.epsilon and key not in existing:
                self.bp.K[self.i] = np.vstack((self.bp.K[self.i], pattern))
                existing.add(key)
                best_added_rc = min(best_added_rc, rc)
                new_column_found = True

        return new_column_found, best_added_rc

    # From the exact-pricing seed, follow the lowest-cost unvisited neighbor that meets stop_rc.
    def solve_greedy_from_seed(self, seed, stop_rc):
        current = np.array(seed, dtype=float, copy=True)
        current[np.where(current > 0.5)] = 1
        current[np.where(current <= 0.5)] = 0
        current[self.i] = 0
        if self.obl:
            current[list(self.obl)] = 1
        for p in self.forb - self.obl:
            current[p] = 0

        existing = {tuple(row.astype(int).tolist()) for row in self.bp.K[self.i]}
        visited = {tuple(current.astype(int).tolist())}
        added_count = 0
        best_added_rc = 0.0

        while True:
            self.bp.check_time_limit()
            best_pattern = None
            best_rc = float("inf")

            for pattern in self._neighbours(current):
                key = tuple(pattern.astype(int).tolist())
                if key in visited:
                    continue
                rc = self._reduced_cost(pattern)
                if rc < best_rc:
                    best_rc = rc
                    best_pattern = pattern

            if best_pattern is None or best_rc > stop_rc:
                break

            current = best_pattern
            key = tuple(current.astype(int).tolist())
            visited.add(key)
            if best_rc < -self.epsilon and key not in existing:
                self.bp.K[self.i] = np.vstack((self.bp.K[self.i], current))
                existing.add(key)
                best_added_rc = min(best_added_rc, best_rc)
                added_count += 1

        return added_count, best_added_rc
