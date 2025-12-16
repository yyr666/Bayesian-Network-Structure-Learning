import numpy as np
from scipy.stats import entropy

entropy_dict = {}

def cost(d, J, i):
    global entropy_dict
    J = J.tolist()
    ndata = d.ndata
    data = d.data
    if len(J) == 0:
        if str([i]) not in entropy_dict.keys():
            unique_states_i, count_i = np.unique(data[:, [i]], axis=0, return_counts=True)
            probability_i = count_i / count_i.sum()
            entropy_dict[str([i])] = entropy(probability_i)
        return entropy_dict[str([i])]

    if str(sorted(J)) not in entropy_dict.keys():
        unique_states_J, counts_J = np.unique(data[:, J], axis=0, return_counts=True)
        probabilities_J = counts_J / counts_J.sum()
        entropy_dict[str(sorted(J))] = entropy(probabilities_J)

    iJ = J.copy()
    iJ = np.insert(iJ, 0, i).tolist()
    if str(sorted(iJ)) not in entropy_dict.keys():
        unique_states_iJ, counts_iJ = np.unique(data[:, iJ], axis=0, return_counts=True)
        probabilities_iJ = counts_iJ / counts_iJ.sum()
        entropy_dict[str(sorted(iJ))] = entropy(probabilities_iJ)

    return entropy_dict[str(sorted(iJ))] - entropy_dict[str(sorted(J))]

def G(d, J, i, C_set, lambda_c):
    """
    Calculate the G component (convex part) of the score for DCA.
    Includes entropy and cluster penalties.
    """
    global entropy_dict
    # J = J.tolist()
    ndata = d.ndata
    data = d.data
    # entropy term
    if len(J) == 0:
        if str([i]) not in entropy_dict.keys():
            unique_states_i, count_i = np.unique(data[:, [i]], axis=0, return_counts=True)
            probability_i = count_i / count_i.sum()
            entropy_dict[str([i])] = entropy(probability_i)
        val = entropy_dict[str([i])]
    else:
        iJ = J.copy()
        iJ = np.insert(iJ, 0, i).tolist()
        if str(sorted(iJ)) not in entropy_dict.keys():
            unique_states_iJ, counts_iJ = np.unique(data[:, iJ], axis=0, return_counts=True)
            probabilities_iJ = counts_iJ / counts_iJ.sum()
            entropy_dict[str(sorted(iJ))] = entropy(probabilities_iJ)
        val = entropy_dict[str(sorted(iJ))]
    # lambda_c term
    for c_index in range(len(C_set)):
        C = C_set[c_index]
        add = 0
        if i in C:
            for j in J:
                if j in C: 
                    add = 1 # there is intersection between J and C
            val += add * lambda_c[c_index] / ndata
    return val

def H(d, J, i, regu_Lambda):
    """
    Calculate the H component (concave part) of the score for DCA.
    Includes entropy of parent set and regularization term (BIC penalty).
    """
    global entropy_dict
    # J = J.tolist()
    ndata = d.ndata
    data = d.data
    # entropy term
    if len(J) == 0:
        val = 0
    else:
        if str(sorted(J)) not in entropy_dict.keys():
            unique_states_J, counts_J = np.unique(data[:, J], axis=0, return_counts=True)
            probabilities_J = counts_J / counts_J.sum()
            entropy_dict[str(sorted(J))] = entropy(probabilities_J)
        val = entropy_dict[str(sorted(J))]
    val -= regu_Lambda * (d.arity[i]-1) * np.prod([d.arity[j] for j in J]) / ndata
    return val


def g(d, x, i, C_set, lambda_c):
    """
    Calculate the subgradient of G at point x.
    """
    global entropy_dict
    sigma = np.argsort(-x).tolist()
    s = quick_subgrad_1(d, i, sigma) + quick_subgrad_2(d, i, sigma, C_set, lambda_c)
    return np.dot(x, s)+entropy_dict[str([i])], s

def quick_subgrad_1(d, i, sigma_origin):
    """
    Helper to calculate subgradient for the entropy part of G.
    """
    global entropy_dict
    n = d.n
    ndata = d.ndata
    data = d.data

    sigma = sigma_origin.copy()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # k is the real index in the dataset
    permuted_data = data[:, sigma]
    permuted_data = np.concatenate((data[:,[i]], permuted_data), axis=1)
    sigma_full = np.insert(sigma,0,i).tolist() # index iJ

    s1 = np.zeros(n-1)
    if str([i]) not in entropy_dict.keys():
        unique_states_i, count_i = np.unique(data[:, [i]], axis=0, return_counts=True)
        probability_i = count_i / count_i.sum()
        entropy_dict[str([i])] = entropy(probability_i)
    prev = entropy_dict[str([i])]
    for k in range(1, n):
        if str(sorted(sigma_full[:k+1])) not in entropy_dict.keys():
            unique_states, counts = np.unique(permuted_data[:, :k+1], axis=0, return_counts=True)
            probabilities = counts / counts.sum()
            entropy_dict[str(sorted(sigma_full[:k+1]))] = entropy(probabilities)
        current = entropy_dict[str(sorted(sigma_full[:k+1]))]

        if sigma[k-1] > i:
            s1[sigma[k-1]-1] = current - prev
        else:
            s1[sigma[k-1]] = current - prev
        prev = current
    return s1

def quick_subgrad_2(d, i, sigma_origin, C_set, lambda_c):
    """
    Helper to calculate subgradient for the cluster penalty part of G.
    """
    n = d.n
    ndata = d.ndata
    sigma = sigma_origin.copy()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1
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
            s2[sigma[k-1]-1] += current - prev
        else:
            s2[sigma[k-1]] += current - prev
        prev = current
    return s2

def h(d, x, i, regu_Lambda):
    """
    Calculate the subgradient of H at point x.
    """
    global entropy_dict
    n = d.n
    ndata = d.ndata
    data = d.data
    
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # k is the real index in the dataset
    permuted_data = data[:, sigma]
    y = np.zeros(n-1)
    prev = 0
    for k in range(1, n):
        if str(sorted(sigma[:k])) not in entropy_dict.keys():
            unique_states, counts = np.unique(permuted_data[:, :k], axis=0, return_counts=True)
            probabilities = counts / counts.sum()
            entropy_dict[str(sorted(sigma[:k]))] = entropy(probabilities)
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

    return np.dot(y, x) - regu_Lambda/ndata*(d.arity[i]-1), y

def linear_subgrad(d, i, regu_Lambda):
    """
    Calculate the linear term added to monotonize H(J) for discrete data.
    """
    global entropy_dict
    data = d.data
    ndata = d.ndata
    n = d.n

    data = np.delete(data,i,1)
    N = list(range(n-1)) # ground set
    
    if str(N) not in entropy_dict.keys():
        unique_states, counts = np.unique(data[:, N], axis=0, return_counts=True)
        probabilities = counts / counts.sum()
        entropy_dict[str(N)] = entropy(probabilities)
    H_N = entropy_dict[str(N)]
    full_penalty = regu_Lambda/ndata * (d.arity[i]-1)
    for k in range(n):
        if k != i:
            full_penalty  = full_penalty * d.arity[k]

    subgrad = np.zeros(n-1)
    for j in list(range(n-1)):
        Nj = N.copy() # N - {j} for j in J
        Nj.remove(j)
        if str(Nj) not in entropy_dict.keys():
            unique_states, counts = np.unique(data[:, Nj], axis=0, return_counts=True)
            probabilities = counts / counts.sum()
            entropy_dict[str(Nj)] = entropy(probabilities)
        subgrad[j] = entropy_dict[str(Nj)] - H_N
        # deal with the penalty term
        if j >= i:
            subgrad[j] += full_penalty * (1 - 1/d.arity[j+1])
        else:
            subgrad[j] += full_penalty * (1 - 1/d.arity[j])
    return subgrad

def h_linear(d, x, i):
    # hl = h(x) + sl*x
    """
    Calculate the linearized version of H: hl = h(x) + sl*x.
    """
    global entropy_dict
    func_val, func_subgrad = h(d, x, i)
    sl = linear_subgrad(d, i)
    return func_val + np.dot(sl.T, x), func_subgrad+sl

def rho(d, x, i, j):
    """
    Calculate the discrete derivative (gain) of h_linear when adding an element j to the set defined by x.
    rho_j(S) = hl(S U {j}) - hl(S)
    """
    global entropy_dict
    xj = x.copy()
    xj[j] = 1 # S union j
    return h_linear(d, xj, i)[0] - h_linear(d, x, i)[0]



