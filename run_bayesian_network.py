import numpy as np
from data import Data
from branch_and_price import Branch_and_Price
import time
import continuous_scores
import gc


def run(data_type, n, N, d, data_index):
    np.random.seed(0)

    # Load data-----------------------------------------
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

    # Set saving information-------------------------------
    save_dir = "/home/yryang/Bayesian_Network/my_bn/Result/"
    if data.data_type=='C':
        save_path = save_dir + 'BnP_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index)
    else:
        if data_index == 0:
            save_path = save_dir + 'lucas'
        elif data_index == 1:
            save_path = save_dir + 'alarm'
        else:
            save_path = save_dir + 'insurance'

    # Run branch and price--------------------------------------
    regu_Lambda = 0.5 * np.log(data.ndata) # for BIC
    method = 'DCA' # pricing method in diving heuristic
    time_limit = 10800

    time1_bnp = time.time()
    bnp = Branch_and_Price(data, regu_Lambda, method, time_limit, save_path)
    sol_X, objVal, K, f = bnp.solve()
    time2_bnp = time.time()

    # Get solution graph and BIC score------------------
    graph = np.zeros((n, n))
    for i in range(n):
        choice = np.argmax(sol_X[i])  # the chosen pattern index
        graph[i,:] = K[i][choice,:] # the chosen pattern
    BIC_score = -objVal # calculate BIC score from objective
    if data_type=='C':
        BIC_score -= n*np.log(N)

    # Print and save results--------------------------------
    print(sol_X)
    f.write(str(sol_X)+'\n')
    print(objVal)
    f.write(str(objVal)+'\n')
    print('Total time ', time2_bnp-time1_bnp)
    f.write('Total time '+str(time2_bnp-time1_bnp)+'\n')
    print(BIC_score)
    f.write(str(BIC_score)+'\n')
    print(graph)
    f.write(str(graph))
    np.savetxt(save_path+'_graph.txt', graph)
    
    # Clean the memory---------------------
    if data_type=='C': # clean
        continuous_scores.ldet_dict = {}
        continuous_scores.evaluated_permutation = {}
    gc.collect()