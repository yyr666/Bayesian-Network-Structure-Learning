import numpy as np
from data import Data
from column_generation import ColumnGeneration
from branch_and_price import Branch_and_Price
# from visualization import plot_graph
import time
import gc
import continuous_scores

def run(data_type, n, N, d, data_index):
    np.random.seed(0)
    if data_type=='C':
        file_dir = "/home/yryang/Bayesian_Network/data/Generate DAGs/Data_"
        file_path =  file_dir + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) +'.txt'
        data = Data(data_type='C')
    else: 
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
        save_path = save_dir + 'DCA_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index)
    else:
        if data_index == 0:
            save_path = save_dir + 'lucas'
        elif data_index == 1:
            save_path = save_dir + 'alarm'
        else:
            save_path = save_dir + 'insurance'

    regu_Lambda = 0.5 * np.log(data.ndata) # for BIC
    method = 'DCA' # 'DCA' for heuristic pricing, 'Exact' for exact pricing
    bnp = Branch_and_Price(data, regu_Lambda, method, 10800, save_path)
    best_sol, best_val = bnp.solve()
    # print('Total time for diving: ', round(end-start),2)
    # f.write('Total tme for diving: ' + str(round(end-start,2)))
    # np.savetxt(save_path+'_graph.txt', graph_mtx)
    
    # if data_type=='C': # clean
    #     continuous_scores.ldet_dict = {}
    #     cg.evaluated_permutation = {}
    #     # continuous_scores.ldet_G_dict = {}
    #     # continuous_scores.ldet_H_dict = {}
    # gc.collect()


    # plot_graph(graph_mtx)