import time
import copy
from node import Node

def split_node(bp, current_node):
    # do branching and solve the two child nodes by solve_node()
    i, j = bp.branching_rule(current_node) # choose i <- j
    if (i, j) != None and (j not in current_node.obligatory_parent[i] 
                            and j not in current_node.forbid_parent[i]):
        # fix a forbid
        print('Solve node for forbidding edge ', i, '<-', j)
        bp.f.write('Solve node for forbidding edge '+str(i)+'<-'+str(j)+'\n')
        obl = copy.deepcopy(current_node.obligatory_parent)
        forb = copy.deepcopy(current_node.forbid_parent)
        desc = copy.deepcopy(current_node.descendants)
        next_node = Node(obl, forb, desc) # copy the node
        next_node.forbid_parent[i].add(j)
        time_solvenode_1 = time.time()
        bp.solve_node(next_node)
        time_solvenode_2 = time.time()
        print('Node Solved using ', time_solvenode_2-time_solvenode_1, ' seconds.')
        bp.f.write('Node Solved using ' + str(time_solvenode_2-time_solvenode_1)+' seconds.\n')
        print('-------------------------------')
        bp.f.write('--------------------------\n')
        # lb1 = next_node.val
        # fix an obligatory
        print('Solve node for forcing edge ', i, '<-', j)
        bp.f.write('Solve node for forcing edge '+str(i)+'<-'+str(j)+'\n')
        obl = copy.deepcopy(current_node.obligatory_parent)
        forb = copy.deepcopy(current_node.forbid_parent)
        desc = copy.deepcopy(current_node.descendants)
        next_node = Node(obl, forb, desc) # copy the node
        next_node.obligatory_parent[i].add(j)
        next_node.descendants[j].add(i)
        next_node.set_hierarchy(i, j) # i (and its descendant) cannot be j's parent
        bp.solve_node(next_node)
        bp.f.write('Node Solved using ' + str(time_solvenode_2-time_solvenode_1)+' seconds.\n')

