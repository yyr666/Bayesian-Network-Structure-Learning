import numpy as np
from data import Data
from branch_and_price import Branch_and_Price
import time
import continuous_scores, discrete_scores
import gc
import gurobipy as gp
import math


# Solve the instance named by (data_type, n, N, d, data_index). The return order is
# BIC score, solve seconds, completion flag, node count, root gap, final gap and
# seconds to the last incumbent improvement. The graph is written to *_graph.txt.
def run(data_type, n, N, d, data_index, discrete_num_states=None, tuning=None):
    tuning = tuning or {}
    # Use the same sequence of random pricing starts for repeat runs with the same seed.
    np.random.seed(int(tuning.get('seed', 0)))

    method = 'DS' # Pricing method used by this release.

    # Load data-----------------------------------------
    if data_type=='C':
        file_dir = "/home/yryang/Bayesian_Network/data/Generate DAGs/C_Data_"
        file_path =  file_dir + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) +'.txt'
        data = Data(data_type='C')
    else: 
        file_dir = "/home/yryang/Bayesian_Network/data/Generate DAGs/D_Data_"
        file_path =  file_dir + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index) +'.txt'
        # Set this to generation-time num_states so both generator
        # and solver use the same (true) arity in the BIC penalty.
        data = Data(data_type='D', known_arity=discrete_num_states)
    
    data.load_data(file_path)
    data.print_data()

    # Set saving information-------------------------------
    if method=='DS':
        save_dir = "/home/yryang/Bayesian_Network/my_bn/Result/"
    else:
        save_dir = "/home/yryang/Bayesian_Network/my_bn/MINLP/"
    if data.data_type=='C':
        save_path = save_dir + 'BnP_C_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index)
    else:
        save_path = save_dir + 'BnP_D_' + str(n) + '_' + str(N) + '_' + str(d) + '_' + str(data_index)

    # Run branch and price--------------------------------------
    regu_Lambda = 0.5 * np.log(data.ndata) # for BIC
    time_limit = 10800

    time1_bnp = time.time()
    bnp = Branch_and_Price(data, regu_Lambda, method, time_limit, save_path, tuning_params=tuning)
    sol_X, objVal, K, f, solved, node_count, root_optimality_gap, final_optimality_gap, time_find_sol = bnp.solve()
    time2_bnp = time.time()
    total_time = time2_bnp-time1_bnp

    # Decode the incumbent with the returned column snapshot. Each row lists one child's parents.
    n = data.n
    graph = np.zeros((n, n))
    for i in range(n):
        choice = np.argmax(sol_X[i])  # the chosen pattern index
        graph[i,:] = K[i][choice,:] # the chosen pattern

    # Convert the minimized objective to the reported score. The continuous convention also subtracts n * log(N).
    BIC_score = -objVal # calculate BIC score from objective
    if data_type=='C':
        BIC_score -= n*np.log(N)

    # Print and save results--------------------------------
    print(sol_X)
    f.write(str(sol_X)+'\n')
    print(objVal)
    f.write(str(objVal)+'\n')
    print('Total time ', total_time)
    f.write('Total time '+str(total_time)+'\n')
    print(BIC_score)
    f.write(str(BIC_score)+'\n')
    print(graph)
    f.write(str(graph))
    np.savetxt(save_path+'_graph.txt', graph)
    
    # Clean the memory---------------------
    if data_type=='C': # clean
        continuous_scores.clear_cache()
    else:
        discrete_scores.clear_cache()
    print('Dictionaries are cleaned!')
    if f is not None and not f.closed:
        f.close()
    # if getattr(bnp, 'f_log', None) is not None and not bnp.f_log.closed:
    #     bnp.f_log.close()
    del bnp
    gc.collect()
    gp.disposeDefaultEnv()

    return BIC_score, total_time, solved, node_count, root_optimality_gap, final_optimality_gap, time_find_sol
