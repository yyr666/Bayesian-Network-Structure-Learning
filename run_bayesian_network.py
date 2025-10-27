import numpy as np
from data import Data
from column_generation import ColumnGeneration
from branch_and_price import Branch_and_Price
# from visualization import plot_graph
import time
import continuous_scores
import gc
import sys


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

    save_dir = "/home/yryang/Bayesian_Network/my_bn/Result/"
    if data.data_type=='C':
        save_path = save_dir + 'BnP_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) + '.txt'
    else:
        if data_index == 0:
            save_path = save_dir + 'lucas'
        elif data_index == 1:
            save_path = save_dir + 'alarm'
        else:
            save_path = save_dir + 'insurance'


    # with open(save_path, 'w', encoding='utf-8') as f:
    #     sys.stdout = f

    data.print_data()

    regu_Lambda = 0.5 * np.log(data.ndata) # for BIC
    method = 'DCA' # 'DCA' for heuristic pricing, 'Exact' for exact pricing


    time1_bnp = time.time()
    bnp = Branch_and_Price(data, regu_Lambda, method, 10800, save_path)
    sol_X, objVal, K, f = bnp.solve()
    time2_bnp = time.time()
    print(sol_X)
    f.write(str(sol_X)+'\n')
    print(objVal)
    f.write(str(objVal)+'\n')
    print('Total time ', time1_bnp-time2_bnp)
    f.write('Total time '+str(time2_bnp-time1_bnp)+'\n')
    graph = np.zeros((n, n))
    for i in range(n):
        choice = np.argmax(sol_X[i])  # the chosen pattern index
        graph[i,:] = K[i][choice,:] # the chosen pattern
    BIC_score = -objVal # calculate BIC score from objective
    if data_type=='C':
        BIC_score -= n*np.log(N)
    print(BIC_score)
    f.write(str(BIC_score)+'\n')
    print(graph)
    f.write(str(graph))


# print('Total time for diving: ', round(end-start),2)
# f.write('Total tme for diving: ' + str(round(end-start,2)))
# np.savetxt(save_path+'_graph.txt', graph_mtx)
    
    if data_type=='C': # clean
        continuous_scores.ldet_dict = {}
    #     cg.evaluated_permutation = {}
    #     # continuous_scores.ldet_G_dict = {}
    #     # continuous_scores.ldet_H_dict = {}
    gc.collect()


    # plot_graph(graph_mtx)