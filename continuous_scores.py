import numpy as np

'''
Use Cholesky decomposition to calculate the cost function for continuous data
'''


ldet_dict = {} # Cache for log-determinant values
evaluated_permutation = {} # dictionary, key: permutation without i; value: s1
evaluated_hl = {}
evaluated_rho = {} # dictionary, key: (i, x); value: rho function

def cost(d, J, i):
    global ldet_dict
    """Calculate the cost for a given parent set J and node i."""
    J = J.tolist()
    ndata = d.ndata
    data = d.data
    if len(J) == 0:
        if str([i]) not in ldet_dict.keys():
            ldet_dict[str([i])] = np.log(np.var(data[:, i]))
        return ldet_dict[str([i])]
    if len(J) == 1:
        if str(sorted(J)) not in ldet_dict.keys():
            ldet_dict[str(sorted(J))] = np.log(np.cov(data[:, J].T) * (ndata - 1) / ndata)
    else:
        if str(sorted(J)) not in ldet_dict.keys():
            ldet_dict[str(sorted(J))] = np.log(np.linalg.det(np.cov(data[:, J].T) * (ndata - 1) / ndata))
    
    iJ = J.copy()
    iJ = np.insert(iJ, 0, i).tolist()
    # print(str(sorted(iJ)))
    # exit()
    if str(sorted(iJ)) not in ldet_dict.keys():
        ldet_dict[str(sorted(iJ))] = np.log(np.linalg.det(np.cov(data[:,iJ].T) * (ndata - 1) / ndata))
    
    return ldet_dict[str(sorted(iJ))] - ldet_dict[str(sorted(J))]

def G(d, J, i, C_set, lambda_c, regu_Lambda):
    """
    Calculate the G component (convex part) of the score for DCA.
    Includes log-determinant, cluster penalty, and regularization.
    """
    global ldet_dict
    # J = J.tolist()
    ndata = d.ndata
    data = d.data
    # ldet term
    if len(J) == 0:
        if str([i]) not in ldet_dict.keys():
            ldet_dict[str([i])] = np.log(np.var(data[:, i]))
        val = ldet_dict[str([i])]
    else:
        iJ = J.copy()
        iJ = np.insert(iJ, 0, i).tolist()
        if str(sorted(iJ)) not in ldet_dict.keys():
            ldet_dict[str(sorted(iJ))] = np.log(np.linalg.det(np.cov(data[:,iJ].T) * (ndata - 1) / ndata))
        val = ldet_dict[str(sorted(iJ))]
    # lambda_c term
    for c_index in range(len(C_set)):
        C = C_set[c_index]
        add = 0
        if i in C:
            for j in J:
                if j in C: 
                    add = 1 # there is intersection between J and C
            val += add * lambda_c[c_index] *2 / ndata
    # regularize term
    val += regu_Lambda * len(J) *2 / ndata
    return val

def H(d, J):
    """
    Calculate the H component (concave part) of the score for DCA.
    Includes the log-determinant of the covariance of the parent set J.
    """
    global ldet_dict
    # J = J.tolist()
    ndata = d.ndata
    data = d.data
    # entropy term
    if len(J) == 0:
        val = 0
    else:
        if str(sorted(J)) not in ldet_dict.keys():
            ldet_dict[str(sorted(J))] = np.log(np.cov(data[:, J].T) * (ndata - 1) / ndata)
        val = ldet_dict[str(sorted(J))]
    return val

def g(d, x, i, C_set, lambda_c, lambda_Xx, regu_Lambda):
    """
    Calculate the subgradient of G at point x.
    Uses Lovasz extension/submodular polyhedron properties.
    """
    global ldet_dict, evaluated_permutation
    n = d.n
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # since previous index was count without i
    if str(sigma) in evaluated_permutation.keys():
        s1 = evaluated_permutation[str(sigma)]
    else:
        s1 = quick_subgrad_1(d, i, sigma, regu_Lambda)
        evaluated_permutation[str(sigma)] = s1
    s2 = quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx)
    s = s1 + s2
    return np.dot(x, s)+ldet_dict[str([i])], s
    # return np.dot(x, s)+np.log(np.var(d.data[:, i])), s

def quick_subgrad_1(d, i, sigma, regu_Lambda): # g with log determinant and regularize
    """
    Helper to calculate subgradient for the log-determinant part of G using Cholesky decomposition.
    """
    global ldet_dict
    n = d.n
    ndata = d.ndata
    sigma_full = np.insert(sigma,0,i).tolist() # index iJ

    permuted_data = d.data[:, sigma_full] # permuted data_iJ
    cov = np.cov(permuted_data.T)* (ndata-1)/ndata
    diag_L = np.diag(np.linalg.cholesky(cov)) # diag of lower triangular matrix

    s1 = np.zeros(n-1) # subgradient for G
    if str([i]) not in ldet_dict.keys():
        ldet_dict[str([i])] = np.sum(2*np.log(diag_L[0]))
    prev = ldet_dict[str([i])] # when J empty
    # prev = np.sum(2*np.log(diag_L[0]))

    for k in range(1, n):
        if str(sorted(sigma_full[:k+1])) not in ldet_dict.keys():
            ldet_dict[str(sorted(sigma_full[:k+1]))] = np.sum(2*np.log(diag_L[:k+1]))
        current = ldet_dict[str(sorted(sigma_full[:k+1]))]
        # current = np.sum(2*np.log(diag_L[:k+1]))

        if sigma[k-1] > i:
            s1[sigma[k-1]-1] = current - prev + regu_Lambda * 2/ndata
        else:
            s1[sigma[k-1]] = current - prev + regu_Lambda * 2/ndata
        prev = current
    return s1 # subgrad_1 for g

def quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx): # g with lambda_c
    """
    Helper to calculate subgradient for the cluster penalty and fixed edges part of G.
    """
    n = d.n
    ndata = d.ndata
    lambda_Xx = np.array([lambda_Xx]).reshape(d.n,d.n)
    prev = 0 # when J empty
    s2 = np.zeros(n-1)
    for k in range(1, n):
        current = 0
        for c_index in range(len(C_set)):
            C = C_set[c_index]
            add = 0
            if i in C:
                for k_index in sigma[:k]:
                    if k_index in C: # there is intersection between J and C
                        add = 1
                current += add * lambda_c[c_index]* 2/ndata
        if sigma[k-1] > i:
            s2[sigma[k-1]-1] = current - prev + lambda_Xx[i,sigma[k-1]]*2/ndata
        else:
            s2[sigma[k-1]] = current - prev + lambda_Xx[i,sigma[k-1]]*2/ndata
        prev = current
    return s2

def h(d, x, i):
    """
    Calculate the subgradient of H at point x.
    """
    global ldet_dict
    n = d.n
    ndata = d.ndata
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1

    permuted_data = d.data[:, sigma] # permuted data_J
    cov = np.cov(permuted_data.T)* (ndata-1)/ndata
    diag_L = np.diag(np.linalg.cholesky(cov)) # the lower triangular matrix

    y = np.zeros(n-1) # subgradient for H
    prev = 0 # when J empty
    for k in range(1, n):
        if str(sorted(sigma[:k])) not in ldet_dict.keys():
            ldet_dict[str(sorted(sigma[:k]))] = np.sum(2*np.log(diag_L[:k]))
        current = ldet_dict[str(sorted(sigma[:k]))]
        # current = np.sum(2*np.log(diag_L[:k]))

        if sigma[k-1] > i:
            y[sigma[k-1]-1] = current - prev
        else:
            y[sigma[k-1]] = current - prev
        prev = current
    return np.dot(x, y), y

def linear_subgrad(d, i): 
    # sl, the linear term added for monotonize H(J)
    # sl[j] = H(N-{j}) - H(N)
    """
    Calculate the linear term added to monotonize H(J).
    sl[j] = H(N-{j}) - H(N)
    """
    global ldet_dict
    data = d.data
    ndata = d.ndata
    n = d.n
    # data = np.delete(data,i,1)
    N = list(range(n)) # ground set
    N.remove(i)
    
    # H_N = np.log(np.linalg.det(np.cov(data.T)* (ndata-1)/ndata))
    H_N = ldet_dict[str(N)]

    subgrad = np.zeros(n-1)
    for j in list(range(n)):
        if j != i:
            Nj = N.copy() # N - {j} for j in J
            Nj.remove(j)
            if str(Nj) not in ldet_dict.keys():
                ldet_dict[str(Nj)] = np.log(np.linalg.det(np.cov(data[:, Nj].T)* (ndata-1)/ndata))
            if j < i:
                subgrad[j] = ldet_dict[str(Nj)] - H_N
            else:
                subgrad[j-1] = ldet_dict[str(Nj)] - H_N
    return subgrad

def h_linear(d, x, i):
    # hl = h(x) + sl*x
    """
    Calculate the linearized version of H: hl = h(x) + sl*x.
    This makes H monotonically non-decreasing.
    """
    global ldet_dict, evaluated_hl
    if str((i, list(x))) in evaluated_hl.keys():
        return evaluated_hl[str((i, list(x)))]
    func_val, func_subgrad = h(d, x, i)
    sl = linear_subgrad(d, i)
    res = func_val + np.dot(sl.T, x)
    evaluated_hl[str((i, list(x)))] = res
    return res

def rho(d, x, i):
    """
    Calculate the discrete derivative (gain) of h_linear when adding an element j to the set defined by x.
    rho_j(S) = hl(S U {j}) - hl(S)
    """
    global ldet_dict, evaluated_rho
    if str((i, list(x))) in evaluated_rho.keys():
        return evaluated_rho[str((i, list(x)))]
    # rho(S) = hl(S U {j}) - hl(S)
    n = len(x)+1
    rho = np.zeros(n-1)
    for j in range(n-1):
        xj = x.copy()
        xj[j] = 1 # S union j
        rho[j] = h_linear(d, xj, i) - h_linear(d, x, i)
    evaluated_rho[str((i, list(x)))] = rho
    return rho







