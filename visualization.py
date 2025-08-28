import networkx as nx
import matplotlib.pyplot as plt

def plot_graph(graph):
    """Plot the graph."""
    n = graph.shape[0]
    G = nx.from_numpy_array(graph.T, create_using=nx.DiGraph)
    # manually set position
    # pos_total = {0:(3,5),1:(3,3),2:(2,3),3:(4,3),4:(5.5,4),5:(6,3),6:(6.5,4),7:(4,2),8:(3.5,1),9:(3,0),10:(7.5,3),11:(7,2),12:(1.5,2),13:(2,4),14:(4,0)}
    # pos = dict((k,pos_total[k]) for k in range(n))
    # nx.draw(G, pos=pos, with_labels=True)
    # plt.show(block=True)