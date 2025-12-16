# Bayesian Network Structural Learning via Branch and Price

This repository contains a Python implementation of a **Branch and Price** algorithm for Bayesian Network Structural Learning (BNSL). The algorithm combines Column Generation (for exploring parent sets) and Row Generation (for enforcing acyclicity) within a Branch and Bound framework to find the optimal Bayesian Network structure that minimizes a cost / maximizes a scoring function (e.g., BIC).

## File Structure

### Core Algorithm
- `branch_and_price.py`: Main class `Branch_and_Price` controlling the Branch and Bound tree, node solving, and pruning.
- `master_problem.py`: Defines the Restricted Master Problem (RMP) using Gurobi. Selects optimal parent set patterns.
- `column_generation.py`: Implements the column generation loop (pricing problem).
- `row_generation.py`: Implements the row generation loop (cycle elimination).
- `branching_rule.py`: Strong branching logic to select the best edge for branching.
- `node.py`: Represents a node in the Branch and Bound search tree, storing constraints (obligatory/forbidden edges) and solutions.
- `split_node.py`: Logic for creating child nodes during branching.

### Solvers & Heuristics
- `dca_solver.py`: Implements the DCA (Difference of Convex functions Algorithm) for solving the pricing problem heuristically.
- `Exact_pricing.py`: Solves the pricing problem exactly using a MIP solver.
- `diving_heuristic.py`: A diving heuristic to quickly find a high-quality feasible integer solution (Upper Bound) at the start.
- `separation_problem.py`: Solves the separation problem to identify violated cluster constraints (cycles).

### Data & Scoring
- `data.py`: Handles data loading and preprocessing.
- `continuous_scores.py`: Score calculations (BIC) and subgradients for Continuous data (Gaussian BNs).
- `discrete_scores.py`: Score calculations (BIC/BDeu) and subgradients for Discrete data.
- `utils.py`: Utility functions for graph operations and initialization.

### Execution
- `run_bayesian_network.py`: Main entry point for running a single instance.
- `parallel.py`: Script for running multiple experiments in parallel/sequence using a task list.
- `run_continuous_data.py` / `run_discrete_data.py`: Specific runner scripts for different data types.
- `test.py`: Testing script.

## Dependencies

- **Python 3.x**
- **Gurobi Optimizer**: Requires `gurobipy` and a valid Gurobi license.
- **NumPy**: `pip install numpy`
- **SciPy**: `pip install scipy`

## Usage

1. **Configure Paths**:
   Update the data paths and save directories in `run_bayesian_network.py` (lines 14-40) to match your local environment.

   ```python
   file_dir = "/path/to/your/data/"
   save_dir = "/path/to/save/results/"
   ```

2. **Run Single Instance**:
   You can run the `run_bayesian_network.py` script (you may need to modify the `run()` call at the bottom or create a wrapper):

   ```bash
   python run_bayesian_network.py
   ```

   Arguments for `run(data_type, n, N, d, data_index)`:
   - `data_type`: 'C' for Continuous, 'D' for Discrete.
   - `n`: Number of nodes (variables).
   - `N`: Number of data samples.
   - `d`: Graph density (avg degree) or identifier.
   - `data_index`: Dataset identifier/seed.

3. **Run Experiments**:
   Use `parallel.py` to run a batch of experiments defined in the `main()` function.

   ```bash
   python parallel.py
   ```

