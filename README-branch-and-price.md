# Bayesian Network Structural Learning via Branch and Price

This Python implementation learns a directed acyclic graph from continuous Gaussian or discrete observations using the Bayesian information criterion (BIC).
It minimizes a sum of local family costs, generating candidate parent sets and cluster inequalities as the search progresses.


## Run one generated instance

The modules import under Python 3.11.5 with the package versions below.
To run the optimization, use an active Gurobi license.

```bash
python -m pip install gurobipy==11.0.3 numpy==1.24.3 scipy==1.11.1 pandas==2.0.3 networkx==3.1
```

Supply a headerless, whitespace-delimited numeric text file with one sample per row and one variable per column.
The discrete example reads `D_Data_10_5000_0.5_0.txt` (10 variables, 5,000 samples, density 0.5, instance 0).
In [`run_bayesian_network.py`](run_bayesian_network.py), set the discrete `file_dir` prefix to your input directory followed by `D_Data_` and set the `DS` branch's `save_dir` to an existing output directory with a trailing separator.
Then run the example from the repository root.

```bash
python run_discrete_data.py
```

For other instances, the filename is `D_Data_<n>_<N>_<d>_<data_index>.txt` or `C_Data_<n>_<N>_<d>_<data_index>.txt`.
For continuous data, set the continuous `file_dir` prefix ending in `C_Data_` and use data with full column rank after centering, as the score uses a Cholesky factorization.
For discrete data, the optional `discrete_num_states` argument accepts a common arity or a list of `n` arities so that the BIC penalty accounts for unobserved states.
If omitted, the runner infers arities from the observations.

## Reproduce the experiment drivers

| Entry point | Input and behavior |
| --- | --- |
| [`run_bayesian_network.py`](run_bayesian_network.py) | Import `run(data_type, n, N, d, data_index, discrete_num_states=None, tuning=None)` to solve one generated instance. |
| [`run_continuous_data.py`](run_continuous_data.py) | Runs `run("C", 10, 5000, 0.5, 4)` when executed or imported. |
| [`run_discrete_data.py`](run_discrete_data.py) | Runs `run("D", 10, 5000, 0.5, 0, 3)` when executed or imported, declaring three states for each variable. |
| [`parallel.py`](parallel.py) | Runs a sequential grid of 80 continuous instances with 20 variables, sample sizes 5,000 and 20,000, four density settings (0.5, 1, 1.5, 2) and instance indices 0–9. |

To run the batch, set `file_dir` in `parallel.main` to an existing output directory with a trailing separator and configure the continuous input prefix for the default grid.

```bash
python parallel.py
```

The batch records each task in `count.txt` before solving it and appends its summary to `instance_results.csv` after the solve returns.
To retry an interrupted task, check for its result row and remove its entry from `count.txt` if the row is missing.
The batch driver uses unlocked files.

## How the solver works

1. [`branch_and_price.py`](branch_and_price.py) starts with the empty parent set for each variable and calls [`diving_heuristic.py`](diving_heuristic.py) to find an initial feasible solution by fixing one family at a time.
    [`warm_start.py`](warm_start.py) can add columns from an optional `GOBNILP_results/GI_mtx_<type>_<n>_<N>_<d>_<data_index>.txt` matrix when the generated-instance name matches.
    The search proceeds without a matching matrix.
2. [`solve_node.py`](solve_node.py) alternates heuristic column generation and row generation on the restricted master LP.
    [`master_problem.py`](master_problem.py) selects one parent set per variable and links each edge variable to the families containing that parent.
    [`row_generation.py`](row_generation.py) and [`separation_problem.py`](separation_problem.py) search for a cluster in which too much LP weight selects parents inside the cluster and add its inequality.
3. [`column_generation.py`](column_generation.py) prices families for each child, using [`small_set_search.py`](small_set_search.py) to enumerate small sets, [`dca_solver.py`](dca_solver.py) for difference-of-convex pricing and [`local_search.py`](local_search.py) for add, drop and swap moves.
    On the exact-pricing pass, [`Exact_pricing.py`](Exact_pricing.py) uses a Gurobi model with lazy cuts to price each child's parent set.
    The node bound is the restricted master objective plus the sum of the negative per-child pricing objectives.
    An integer restricted master with lazy cycle cuts searches for an improved feasible graph.
4. The tree processes open nodes in best-bound order.
    [`branching_rule.py`](branching_rule.py) probes both restrictions on a fractional edge, [`split_node.py`](split_node.py) solves the two children and [`node.py`](node.py) carries their required and forbidden edges.
    [`utils.py`](utils.py) initializes the column pool and identifies cycles in candidate integer graphs.

[`data.py`](data.py) stores the sample matrix and discrete arities.
[`continuous_scores.py`](continuous_scores.py) computes Gaussian family costs from log determinants, and [`discrete_scores.py`](discrete_scores.py) computes conditional entropies from observed state counts.
Both modules cache quantities for the current instance.

### Default settings

| Setting | Value used by the code |
| --- | --- |
| BIC penalty multiplier | $\tfrac{1}{2}\log N$, using the number of loaded samples. |
| Search time limit | 10,800 seconds per instance. If the lower bound is missing, the solver can extend the deadline for a certification pass (60 seconds by default). |
| Heuristic pricing | Enumerate sets of up to 3 parents and run at most 10 restricted-master iterations per heuristic column-generation call. |
| Follow-up local search | When an exact reduced cost falls below `stop_rc` (default −10), search its neighborhood for additional columns. |
| Enumeration trigger | At least 10 counted nodes and an absolute upper–lower bound gap below 100 in the tree loop. |
| Random starts | The runner sets NumPy's seed to 0 by default. Pass `tuning={"seed": 17}` to `run` to select a different seed. |

## Read the results

| Output | Interpretation |
| --- | --- |
| `*_graph.txt` | Adjacency matrix of the incumbent. Entry `graph[i, j] = 1` represents the edge from parent `j` to child `i`. |
| `*_results.txt` | Search trace, incumbent family weights, minimized objective, elapsed solve time, reported BIC and adjacency matrix. |
| `*_Exact_Pricing_Log.txt` | Gurobi log and evaluation timing for the DS exact-pricing solves. |
| `instance_results.csv` | Batch summaries with score, elapsed solve time, time of the last incumbent improvement, search node count, completion flag and root/final gaps. |

The discrete score reported by the runners is `-objVal`, and the continuous score is `-objVal - n * log(N)`.
The root and final gaps are ratios, computed as `(UB - LB) / abs(LB)` for a finite, nonzero lower bound outside the numerical tolerance.
A timeout caught in the tree search sets `solved=False`.
A timeout during the initial dive can propagate to the caller.
The runner needs an incumbent to write the graph.
The `solved` flag records how the search ended.
The current implementation also drops a node if its restricted integer master is infeasible, although that test alone cannot certify infeasibility over every possible parent set.
