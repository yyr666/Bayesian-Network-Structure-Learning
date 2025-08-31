import numpy as np
from data import Data
from column_generation import ColumnGeneration
from column_generation_diving import ColumnGeneration_diving
# from visualization import plot_graph
import time
import gc
import continuous_scores

def run(data_type, n, N, d, data_index):
    np.random.seed(0)
    # data_type = input('Discrete or Continuous (D or C): ')
    if data_type=='C':
        # n = input('Number of nodes: ')
        # density = input('Density of the graph (e.g.0.2): ')
        # data_index = input('Data index: ')
        file_dir = "/home/yryang/Bayesian_Network/data/Generate DAGs/Data_"
        file_path =  file_dir + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) +'.txt'
        data = Data(data_type='C')
    else: # data_type=='D'
        # data_index = input('Data index: ')
        file_dir = "/home/yryang/Bayesian_Network/data/"
        if data_index == 0:
            file_path = file_dir + 'lucas.txt'
        elif data_index == 1:
            file_path = file_dir + 'alarm.txt'
        else:
            file_path = file_dir + 'insurance.txt'
        data = Data(data_type='D')
    
    data.load_data(file_path)
    data.print_data()

    save_dir = "/home/yryang/Bayesian_Network/my_bn/Result/"
    if data.data_type=='C':
        save_path = save_dir + 'DCA_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) #+'.txt'
        #save_path = save_dir + 'presolve_warmstart.txt'
    else:
        if data_index == 0:
            save_path = save_dir + 'lucas'
        elif data_index == 1:
            save_path = save_dir + 'alarm'
        else: # data_index==2
            save_path = save_dir + 'insurance'

    regu_Lambda = 0.5 * np.log(data.ndata) # for BIC
    method = 'DCA' # 'DCA' for pure DC Algorithm or 'HC' for adding hill climbing
    time_limit = 10800 # 3 hours
    cg = ColumnGeneration_diving(data, regu_Lambda, method, time_limit, save_path)
    start = time.time()
    graph_mtx, f = cg.column_generation()
    end = time.time()
    print('Total time for CG: ', round(end-start),2)
    f.write('Total tme for CG: ' + str(round(end-start,2)))
    np.savetxt(save_path+'_graph.txt', graph_mtx)
    
    if data_type=='C': # clean
        continuous_scores.ldet_dict = {}
        cg.evaluated_permutation = {}
        # continuous_scores.ldet_G_dict = {}
        # continuous_scores.ldet_H_dict = {}
    gc.collect()


    # plot_graph(graph_mtx)