import numpy as np
import pandas as pd
from scipy.stats import entropy
import math

entropy_dict = {}
small_set_cost_dict = {}
evaluated_permutation_1 = {}
evaluated_permutation_2 = {}
evaluated_rho_1 = {}
evaluated_rho_2 = {}

# Repeated sample rows share one state vector and contribute their multiplicity to each marginal count.
total_unique_states = None
total_counts = None


def clear_cache():
    global total_unique_states, total_counts
    entropy_dict.clear()
    small_set_cost_dict.clear()
    evaluated_permutation_1.clear()
    evaluated_permutation_2.clear()
    evaluated_rho_1.clear()
    evaluated_rho_2.clear()
    total_unique_states = None
    total_counts = None

def cost(d, J, i):
    global entropy_dict, small_set_cost_dict, total_unique_states, total_counts
    J = J.tolist()

    if total_unique_states is None:
        total_unique_states, total_counts = np.unique(d.data, axis=0, return_counts = True)


    if len(J) < 3:
        key = (i, tuple(sorted(J)))
        if key in small_set_cost_dict:
            return small_set_cost_dict[key]

    ndata = d.ndata
    data = d.data
    if len(J) == 0:
        if str([i]) not in entropy_dict.keys():
            unique_states, inverse, _ = np.unique(total_unique_states[:,[i]], axis=0, return_counts=True, return_inverse=True)
            count_i = np.bincount(inverse, weights=total_counts, minlength=len(unique_states)).astype(total_counts.dtype)
            probability_i = count_i / count_i.sum()
            entropy_dict[str([i])] = entropy(probability_i)
        small_set_cost_dict[key] = entropy_dict[str([i])]
        return entropy_dict[str([i])]

    if str(sorted(J)) not in entropy_dict.keys():
        unique_states, inverse, _ = np.unique(total_unique_states[:,J], axis=0, return_counts=True, return_inverse=True)
        counts_J = np.bincount(inverse, weights=total_counts, minlength=len(unique_states)).astype(total_counts.dtype)
        probabilities_J = counts_J / counts_J.sum()
        entropy_dict[str(sorted(J))] = entropy(probabilities_J)

    iJ = J.copy()
    iJ = np.insert(iJ, 0, i).tolist()
    if str(sorted(iJ)) not in entropy_dict.keys():
        unique_states, inverse, _ = np.unique(total_unique_states[:,iJ], axis=0, return_counts=True, return_inverse=True)
        counts_iJ = np.bincount(inverse, weights=total_counts, minlength=len(unique_states)).astype(total_counts.dtype)
        probabilities_iJ = counts_iJ / counts_iJ.sum()
        entropy_dict[str(sorted(iJ))] = entropy(probabilities_iJ)
    # The local likelihood cost per sample is the empirical conditional entropy H(i,J) - H(J).
    val = entropy_dict[str(sorted(iJ))] - entropy_dict[str(sorted(J))]

    if len(J) < 3:
        small_set_cost_dict[key] = val

    return val


# Sort the parent weights excluding child i to form nested parent sets. Successive
# entropy increments give a subgradient. g adds the dual terms and returns (value, subgradient).
def g(d, x, i, C_set, lambda_c, lambda_Xx):
    global entropy_dict, evaluated_permutation_1
    n = d.n
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # index is count without i
    if str(sigma) in evaluated_permutation_1.keys():
        s1 = evaluated_permutation_1[str(sigma)]
    else:
        s1 = quick_subgrad_1(d, i, sigma)
        evaluated_permutation_1[str(sigma)] = s1
    s2 = quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx)
    s = s1 + s2
    return np.dot(x, s)+entropy_dict[str([i])], s

# Evaluate the joint-entropy extension alone for cuts in the exact model, which adds the master dual terms explicitly.
def g1(d, x, i):
    global entropy_dict, evaluated_permutation_1, total_unique_states, total_counts
    n = d.n
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # index is count without i
    if str(sigma) in evaluated_permutation_1.keys():
        s = evaluated_permutation_1[str(sigma)]
    else:
        s = quick_subgrad_1(d, i, sigma)
        evaluated_permutation_1[str(sigma)] = s
    return np.dot(x, s)+entropy_dict[str([i])], s
    

# Build marginal counts from large prefixes down to small ones, then take forward
# entropy differences along the same order to fill the subgradient coordinates.
def quick_subgrad_1(d, i, sigma):
    global entropy_dict, total_unique_states, total_counts
    n = d.n
    ndata = d.ndata
    data = d.data

    sigma_full = np.insert(sigma,0,i).tolist() # index iJ

    total_unique_used = False
    unique_states_df = None
    for k in range(n-1, -1, -1):
        iJ = sigma_full[:k+1]
        if str(sorted(iJ)) not in entropy_dict.keys():
            if total_unique_used == False:
                unique_states_arr, inverse = np.unique(total_unique_states[:, iJ], axis=0, return_inverse=True)
                unique_states_df = pd.DataFrame(unique_states_arr, columns=iJ)
                counts = np.bincount(inverse, weights=total_counts, minlength=len(unique_states_arr)).astype(total_counts.dtype)
                total_unique_used = True
            else:
                reduced_states = unique_states_df.loc[:, iJ].to_numpy()
                unique_states_arr, inverse = np.unique(reduced_states, axis=0, return_inverse=True)
                unique_states_df = pd.DataFrame(unique_states_arr, columns=iJ)
                counts = np.bincount(inverse, weights=counts, minlength=len(unique_states_arr)).astype(counts.dtype)
            probabilities = counts / counts.sum()
            entropy_dict[str(sorted(iJ))] = entropy(probabilities)
    
    s1 = np.zeros(n-1)
    prev = entropy_dict[str([i])]
    for k in range(1, n):
        current = entropy_dict[str(sorted(sigma_full[:k+1]))]
        if sigma[k-1] > i:
            s1[sigma[k-1]-1] = current - prev
        else:
            s1[sigma[k-1]] = current - prev
        prev = current
    return s1

def quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx):
    n = d.n
    ndata = d.ndata
    lambda_Xx = np.array([lambda_Xx]).reshape(d.n,d.n)

    s2 = np.zeros(n-1)
    prev = 0
    for k in range(1, n):
        current = 0
        for c_index in range(len(C_set)):
            C = C_set[c_index]
            add = 0
            if i in C:
                for k_index in sigma[:k]:
                    if k_index in C: # there is intersection between J and C
                        add = 1
                current += add * lambda_c[c_index]/ndata
        if sigma[k-1] > i:
            s2[sigma[k-1]-1] += current - prev + lambda_Xx[i,sigma[k-1]]/ndata
        else:
            s2[sigma[k-1]] += current - prev + lambda_Xx[i,sigma[k-1]]/ndata
        prev = current
    return s2

# At a binary family J, h is H(J) minus its BIC penalty divided by the sample count.
# Consequently g - h includes conditional entropy and a positive parameter penalty.
def h(d, x, i, regu_Lambda):
    global entropy_dict, evaluated_permutation_2, total_unique_states, total_counts
    n = d.n
    ndata = d.ndata
    data = d.data
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1
    if str(sigma) in evaluated_permutation_2.keys():
        y = evaluated_permutation_2[str(sigma)]
        return np.dot(x, y)- regu_Lambda/ndata*(d.arity[i]-1), y
    
    total_unique_used = False
    unique_states_df = None
    for k in range(n-1, 0, -1):
        J = sigma[:k]
        if str(sorted(J)) not in entropy_dict.keys():
            if total_unique_used == False:
                unique_states_arr, inverse = np.unique(total_unique_states[:, J], axis=0, return_inverse=True)
                unique_states_df = pd.DataFrame(unique_states_arr, columns=J)
                counts = np.bincount(inverse, weights=total_counts, minlength=len(unique_states_arr)).astype(total_counts.dtype)
                total_unique_used = True
            else:
                reduced_states = unique_states_df.loc[:, J].to_numpy()
                unique_states_arr, inverse = np.unique(reduced_states, axis=0, return_inverse=True)
                unique_states_df = pd.DataFrame(unique_states_arr, columns=J)
                counts = np.bincount(inverse, weights=counts, minlength=len(unique_states_arr)).astype(counts.dtype)
            probabilities = counts / counts.sum()
            entropy_dict[str(sorted(J))] = entropy(probabilities)
        
    y = np.zeros(n-1)
    prev = 0
    for k in range(1, n):
        current = entropy_dict[str(sorted(sigma[:k]))]
        if sigma[k-1] > i:
            y[sigma[k-1]-1] = current - prev
        else:
            y[sigma[k-1]] = current - prev
        prev = current

    # deal with penalty term
    prev = regu_Lambda/ndata*(d.arity[i]-1)
    for k in range(n-1):
        current = prev * d.arity[sigma[k]]
        penalty = current - prev
        if sigma[k] > i:
            y[sigma[k]-1] -= penalty
        else:
            y[sigma[k]] -= penalty
        prev = current

    evaluated_permutation_2[str(sigma)] = y
    return np.dot(y, x) - regu_Lambda/ndata*(d.arity[i]-1), y

def get_key(i, x):
    # Convert x to a tuple of integers (0 or 1) to ensure stable keys
    # regardless of float precision or numpy types.
    if isinstance(x, list):
        x_canonical = tuple(int(round(xi)) for xi in x)
    else:
        x_canonical = tuple(int(round(xi)) for xi in x)
    return str((i, x_canonical))

def rho(d, x, i, regu_Lambda):
    # rho_j(J) = H(J U {j}) - H(J)
    global entropy_dict, evaluated_rho_1
    key = get_key(i, x)
    if key in evaluated_rho_1.keys():
        return evaluated_rho_1[key]
    n = d.n
    data = d.data
    ndata = d.ndata

    rho = np.zeros(n-1)
    x_full = np.insert(x, i, 0)
    J = np.where(x_full>0.5)[0].tolist()
    if str(sorted(J)) not in entropy_dict.keys():
        unique_states_J, counts_J = np.unique(data[:, J], axis=0, return_counts=True)
        probabilities_J = counts_J / counts_J.sum()
        entropy_dict[str(sorted(J))] = entropy(probabilities_J)
    H_J = entropy_dict[str(sorted(J))] - regu_Lambda/ndata*(d.arity[i]-1)*math.prod([d.arity[j] for j in J])

    for j in range(n-1):
        Jj = J.copy()
        if j < i and j not in Jj:
            Jj.append(j)
        if j >= i and j+1 not in Jj:
            Jj.append(j+1)
        if str(sorted(Jj)) not in entropy_dict.keys():
            unique_states_Jj, counts_Jj = np.unique(data[:, Jj], axis=0, return_counts=True)
            probabilities_Jj = counts_Jj / counts_Jj.sum()
            entropy_dict[str(sorted(Jj))] = entropy(probabilities_Jj) 
        rho[j] = (entropy_dict[str(sorted(Jj))] 
        - regu_Lambda/ndata*(d.arity[i]-1)*math.prod([d.arity[j] for j in Jj])) - H_J
    evaluated_rho_1[key] = rho
    return rho

def rho2(d, x, i, regu_Lambda):
    # rho2_j(J) = H(J) - H(J-{j})
    global entropy_dict, evaluated_rho_2
    key = get_key(i, x)
    if key in evaluated_rho_2.keys():
        return evaluated_rho_2[key]
    n = d.n
    data = d.data
    ndata = d.ndata

    x_full = np.insert(x, i, 0)
    J = np.where(x_full>0.5)[0].tolist()
    if str(sorted(J)) not in entropy_dict.keys():
        unique_states_J, counts_J = np.unique(data[:, J], axis=0, return_counts=True)
        probabilities_J = counts_J / counts_J.sum()
        entropy_dict[str(sorted(J))] = entropy(probabilities_J)
    H_J = entropy_dict[str(sorted(J))] - regu_Lambda/ndata*(d.arity[i]-1)*math.prod([d.arity[j] for j in J])
    rho = np.zeros(n-1)
    for j in range(n-1):
        Jj = J.copy()
        if j<i and j in Jj:
            Jj.remove(j)
        if j>=i and j+1 in Jj:
            Jj.remove(j+1)
        if str(sorted(Jj)) not in entropy_dict.keys():
            unique_states_Jj, counts_Jj = np.unique(data[:, Jj], axis=0, return_counts=True)
            probabilities_Jj = counts_Jj / counts_Jj.sum()
            entropy_dict[str(sorted(Jj))] = entropy(probabilities_Jj)
        rho[j] = H_J - (entropy_dict[str(sorted(Jj))]
                        - regu_Lambda/ndata*(d.arity[i]-1)*math.prod([d.arity[j] for j in Jj]))
    evaluated_rho_2[key] = rho
    return rho

