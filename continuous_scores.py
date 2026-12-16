import numpy as np

# These caches belong to one data set. The runners clear them between instances.
ldet_dict = {}
small_set_cost_dict = {}
evaluated_permutation_1 = {}
evaluated_permutation_2 = {}
evaluated_rho_1 = {}
evaluated_rho_2 = {}
cov_mtx = None


def clear_cache():
    global cov_mtx
    ldet_dict.clear()
    small_set_cost_dict.clear()
    evaluated_permutation_1.clear()
    evaluated_permutation_2.clear()
    evaluated_rho_1.clear()
    evaluated_rho_2.clear()
    cov_mtx = None

def cost(d, J, i):
    global ldet_dict, small_set_cost_dict, cov_mtx
    J = J.tolist()
    
    if len(J) < 3:
        key = (i, tuple(sorted(J)))
        if key in small_set_cost_dict:
            return small_set_cost_dict[key]

    ndata = d.ndata
    data = d.data
    if cov_mtx is None:
        cov_mtx = np.cov(data.T) * (ndata-1)/ndata

    if len(J) == 0:
        if str([i]) not in ldet_dict.keys():
            ldet_dict[str([i])] = np.log(np.var(data[:, i]))
        small_set_cost_dict[key] = ldet_dict[str([i])]
        return ldet_dict[str([i])]
    if len(J) == 1:
        if str(sorted(J)) not in ldet_dict.keys():
            ldet_dict[str(sorted(J))] = np.log(cov_mtx[np.ix(J, J)])
    else:
        if str(sorted(J)) not in ldet_dict.keys():
            ldet_dict[str(sorted(J))] = np.log(np.linalg.det(cov_mtx[np.ix_(J, J)]))
    
    iJ = J.copy()
    iJ = np.insert(iJ, 0, i).tolist()
    if str(sorted(iJ)) not in ldet_dict.keys():
        ldet_dict[str(sorted(iJ))] = np.log(np.linalg.det(cov_mtx[np.ix_(iJ, iJ)]))
    # The log conditional variance equals log det Cov(i,J) minus log det Cov(J).
    val = ldet_dict[str(sorted(iJ))] - ldet_dict[str(sorted(J))]

    if len(J) < 3:
        small_set_cost_dict[key] = val

    return val


# Pricing represents a parent set by x with coordinate i omitted. Sorting x gives
# nested parent sets for the Lovasz extension. g and h return (value, subgradient).
def g(d, x, i, C_set, lambda_c, lambda_Xx, regu_Lambda):
    global ldet_dict, evaluated_permutation_1
    n = d.n
    sigma = np.argsort(-x).tolist()

    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # index is count without i
    if str(sigma) in evaluated_permutation_1.keys():
        s1 = evaluated_permutation_1[str(sigma)]
    else:
        s1 = quick_subgrad_1(d, i, sigma, regu_Lambda)
        evaluated_permutation_1[str(sigma)] = s1
    s2 = quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx)
    s = s1 + s2
    return np.dot(x, s)+ldet_dict[str([i])], s

# The exact model handles the cluster and edge duals explicitly. Its cuts use g1,
# which contains the joint log determinant and the BIC contribution for parent count.
def g1(d, x, i, regu_Lambda):
    global ldet_dict, evaluated_permutation_1
    n = d.n
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1 # index is count without i
    if str(sigma) in evaluated_permutation_1.keys():
        s1 = evaluated_permutation_1[str(sigma)]
    else:
        s1 = quick_subgrad_1(d, i, sigma, regu_Lambda)
        evaluated_permutation_1[str(sigma)] = s1
    return np.dot(x, s1)+ldet_dict[str([i])], s1

def quick_subgrad_1(d, i, sigma, regu_Lambda): 
    global ldet_dict
    n = d.n
    ndata = d.ndata
    sigma_full = np.insert(sigma,0,i).tolist() # index iJ

    # permuted_data = d.data[:, sigma_full] # permuted data_iJ
    # A single Cholesky factor gives log determinants for all leading subsets in this permutation.
    cov = cov_mtx[np.ix_(sigma_full, sigma_full)]
    diag_L = np.diag(np.linalg.cholesky(cov)) # diag of lower triangular matrix

    s1 = np.zeros(n-1) # subgradient for G
    if str([i]) not in ldet_dict.keys():
        ldet_dict[str([i])] = np.sum(2*np.log(diag_L[0]))
    prev = ldet_dict[str([i])]

    for k in range(1, n):
        if str(sorted(sigma_full[:k+1])) not in ldet_dict.keys():
            ldet_dict[str(sorted(sigma_full[:k+1]))] = np.sum(2*np.log(diag_L[:k+1]))
        current = ldet_dict[str(sorted(sigma_full[:k+1]))]

        if sigma[k-1] > i:
            s1[sigma[k-1]-1] = current - prev + regu_Lambda * 2/ndata
        else:
            s1[sigma[k-1]] = current - prev + regu_Lambda * 2/ndata
        prev = current
    return s1

# For a cluster containing child i, its dual enters when the first parent in that cluster joins the prefix.
# The edge-link dual contributes at its own parent's position.
def quick_subgrad_2(d, i, sigma, C_set, lambda_c, lambda_Xx): # g with lambda_c
    n = d.n
    ndata = d.ndata
    lambda_Xx = np.array([lambda_Xx]).reshape(d.n,d.n)
    prev = 0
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

# At a binary parent set J, h is log det Cov(J), the term subtracted from the joint log determinant in g.
def h(d, x, i):
    global ldet_dict, evaluated_permutation_2
    n = d.n
    ndata = d.ndata
    sigma = np.argsort(-x).tolist()
    for k in range(n-1):
        if sigma[k] >= i:
            sigma[k] += 1
    if str(sigma) in evaluated_permutation_2.keys():
        y = evaluated_permutation_2[str(sigma)]
        return np.dot(x, y), y

    # permuted_data = d.data[:, sigma] # permuted data_J
    cov = cov_mtx[np.ix_(sigma, sigma)]
    diag_L = np.diag(np.linalg.cholesky(cov)) # the lower triangular matrix

    y = np.zeros(n-1) # subgradient for H
    prev = 0 # when J empty
    for k in range(1, n):
        if str(sorted(sigma[:k])) not in ldet_dict.keys():
            ldet_dict[str(sorted(sigma[:k]))] = np.sum(2*np.log(diag_L[:k]))
        current = ldet_dict[str(sorted(sigma[:k]))]

        if sigma[k-1] > i:
            y[sigma[k-1]-1] = current - prev
        else:
            y[sigma[k-1]] = current - prev
        prev = current
    evaluated_permutation_2[str(sigma)] = y
    return np.dot(x, y), y


def get_key(i, x):
    # Convert x to a tuple of integers (0 or 1) to ensure stable keys
    # regardless of float precision or numpy types.
    if isinstance(x, list):
        x_canonical = tuple(int(round(xi)) for xi in x)
    else:
        x_canonical = tuple(int(round(xi)) for xi in x)
    return str((i, x_canonical))


def rho(d, x, i):
    # rho_j(J) = H(J U {j}) - H(J)
    global ldet_dict, evaluated_rho_1
    key = get_key(i, x)
    if key in evaluated_rho_1.keys():
        return evaluated_rho_1[key]
    n = d.n
    data = d.data
    ndata = d.ndata

    rho = np.zeros(n-1)
    x_full = np.insert(x, i, 0)
    J = np.where(x_full>0.5)[0].tolist()
    if str(sorted(J)) not in ldet_dict.keys():
        ldet_dict[str(sorted(J))] = np.log(np.linalg.det(cov_mtx[np.ix_(J, J)]))
    H_J = ldet_dict[str(sorted(J))]

    for j in range(n-1):
        Jj = J.copy()
        if j < i and j not in Jj:
            Jj.append(j)
        if j >= i and j+1 not in Jj:
            Jj.append(j+1)
        if str(sorted(Jj)) not in ldet_dict.keys():
            ldet_dict[str(sorted(Jj))] = np.log(np.linalg.det(cov_mtx[np.ix_(Jj, Jj)]))
        rho[j] = ldet_dict[str(sorted(Jj))] - H_J
    evaluated_rho_1[key] = rho
    return rho

def rho2(d, x, i):
    # rho2_j(J) = H(J) - H(J-{j})
    global ldet_dict, evaluated_rho_2
    key = get_key(i, x)
    if key in evaluated_rho_2.keys():
        return evaluated_rho_2[key]
    n = d.n
    data = d.data
    ndata = d.ndata

    x_full = np.insert(x, i, 0)
    J = np.where(x_full>0.5)[0].tolist()
    if str(sorted(J)) not in ldet_dict.keys():
        ldet_dict[str(sorted(J))] = np.log(np.linalg.det(cov_mtx[np.ix_(J, J)]))
    H_J = ldet_dict[str(sorted(J))]
    rho = np.zeros(n-1)
    for j in range(n-1):
        Jj = J.copy()
        if j<i and j in Jj:
            Jj.remove(j)
        if j>=i and j+1 in Jj:
            Jj.remove(j+1)
        if str(sorted(Jj)) not in ldet_dict.keys():
            ldet_dict[str(sorted(Jj))] = np.log(np.linalg.det(cov_mtx[np.ix_(Jj, Jj)]))
        rho[j] = H_J - ldet_dict[str(sorted(Jj))]
    evaluated_rho_2[key] = rho
    return rho

