
class Node:
    """
    Represent a node in the Branch-and-Price search tree.
    Each node corresponds to a subproblem with specific constraints on edges (obligatory or forbidden).
    """
    def __init__(self, obligatory_parent, forbid_parent, descendants):
        """
        Initialize the Node.

        Args:
            obligatory_parent (dict): Dictionary mapping node indices to sets of obligatory parent indices.
                                      {i: {j1, j2, ...}} means j1->i, j2->i are required.
            forbid_parent (dict): Dictionary mapping node indices to sets of forbidden parent indices.
                                  {i: {j1, j2, ...}} means j1->i, j2->i are forbidden.
            descendants (dict): Dictionary storing descendant information to maintain acyclicity or hierarchy.
                                {i: {j1, j2, ...}} means j1, j2 are descendants of i.
        """
        self.n = len(obligatory_parent.keys())
        self.obligatory_parent = obligatory_parent # {i: {j1, j2,...}}
        self.forbid_parent = forbid_parent # {i: {j1, j2, ...}}
        self.descendants = descendants # {i: {j1, j2, ...}}, for setting hierarchy
        self.sol_X = None # for chosen parent set pattern variables solution
        self.sol_x = None # for edge existence variables solution
        self.val = None # the Master problem objective value for this node
        self.completely_solved = None # Boolean, whether the node is exactly solved (until reduced cost for exact pricing all nonnegative)
        self.integer_incomplete_sol = False # Boolean, true if an integer solution is found without completely solved
    
    def set_hierarchy(self, i, j): 
        """
        Update hierarchy constraints when forcing edge j -> i.
        To prevent cycles, if i is a descendant of j (or i depends on j), 
        we must forbid edges from descendants of i to ancestors of j.
        
        Args:
            i (int): Child node index.
            j (int): Parent node index.
        """
        # when forcing i<-j, forbid pa(j)<-des(i)
        for low_index in range(self.n):
            for high_index in range(self.n):
                if ((low_index==i or low_index in self.descendants[i])
                    and (high_index==j or j in self.descendants[high_index])):
                    self.forbid_parent[high_index].add(low_index)

