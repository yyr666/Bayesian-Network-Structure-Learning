
class Node:
    """
    Represent a node in the Branch-and-Price search tree.
    Each node corresponds to a subproblem with specific constraints on edges (obligatory or forbidden).
    """
    def __init__(self, obligatory_parent, forbid_parent, descendants):
       
        self.n = len(obligatory_parent.keys())
        self.obligatory_parent = obligatory_parent # {i: {j1, j2,...}}
        self.forbid_parent = forbid_parent # {i: {j1, j2, ...}}
        self.descendants = descendants # {i: {j1, j2, ...}}, for setting hierarchy
        self.sol_X = None # for chosen parent set pattern variables solution
        self.sol_x = None # for edge existence variables solution
        self.val = None # Lower bound for this search node, including the pricing correction.
        self.completely_solved = None # Boolean, whether the node is exactly solved (until reduced cost for exact pricing all nonnegative)
        self.integer_incomplete_sol = False # Boolean, true if an integer solution is found without completely solved
    
    def set_hierarchy(self, i, j): 
        
        # With j -> i required, forbid edges from i or its recorded descendants
        # back to j or any vertex that already lists j as a descendant.
        for low_index in range(self.n):
            for high_index in range(self.n):
                if ((low_index==i or low_index in self.descendants[i])
                    and (high_index==j or j in self.descendants[high_index])):
                    self.forbid_parent[high_index].add(low_index)

