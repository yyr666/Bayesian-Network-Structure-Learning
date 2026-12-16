import os
import csv
# import timer
import run_bayesian_network

def read_excuted_tasks(filename):
    """Reads completed task numbers from the file."""
    completed_tasks = set()
    if os.path.exists(filename):
        with open(filename, 'r') as file:
            for line in file:
                completed_tasks.add((line.strip()))
    return completed_tasks

def write_excuted_task(filename, task_number):
    """Writes a task number to the file indicating it has been excuted."""
    with open(filename, 'a') as file:
        file.write(f"{task_number}\n")


def write_instance_result(csv_file, data_type, n, N, d, data_index, score, run_time, time_find_sol, solved, node_count, root_optimality_gap, final_optimality_gap):
    headers = ['data_type', 'n', 'N', 'd', 'data_index', 'score', 'time', 'time_find_sol', 'solved', 'node_count', 'root_optimality_gap', 'final_optimality_gap']
    needs_header = not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0
    with open(csv_file, 'a', newline='') as file:
        writer = csv.writer(file)
        if needs_header:
            writer.writerow(headers)
        writer.writerow([
            data_type,
            n,
            N,
            d,
            data_index,
            f"{score:.2f}",
            f"{run_time:.2f}",
            f"{time_find_sol:.2f}",
            solved,
            node_count,
            "nan" if root_optimality_gap is None else f"{root_optimality_gap:.6f}",
            "nan" if final_optimality_gap is None else f"{final_optimality_gap:.6f}"
        ])

# Run the Cartesian product below sequentially. The five fields of each tuple form
# its key in count.txt, so restarting with the same grid skips previously claimed tasks.
def main():
    data_type_ls = ['C']
    n_ls = [20] # 20, 25
    N_ls = [5000, 20000] # 20000
    d_ls = [0.5, 1, 1.5, 2] # 1, 1.5, 2
    id_ls = list(range(10))
    n_states = None # arity for discrete data

    file_dir = "/home/yryang/Bayesian_Network/my_bn/Result/"
    if not os.path.exists(file_dir+'count.txt'):
        with open(file_dir+'count.txt', 'w') as file:
            file.write('')
    count_file = file_dir+'count.txt'
    result_csv = file_dir+'instance_results.csv'

    for data_type in data_type_ls:
        for n in n_ls:
            for N in N_ls:
                for d in d_ls:
                    for data_index in id_ls:
                        if str((data_type, n, N, d, data_index)) not in read_excuted_tasks(count_file):
                            # Record the task before solving it. Interrupted runs leave a claim even if no CSV row was written.
                            write_excuted_task(count_file, str((data_type, n, N, d, data_index)))
                            print(f"Running Task {(data_type, n, N, d, data_index)}")
                            if data_type == 'C':
                                score, run_time, solved, node_count, root_optimality_gap, final_optimality_gap, time_find_sol = run_bayesian_network.run(data_type, n, N, d, data_index)
                            else:
                                score, run_time, solved, node_count, root_optimality_gap, final_optimality_gap, time_find_sol = run_bayesian_network.run(data_type, n, N, d, data_index, n_states)
                            write_instance_result(result_csv, data_type, n, N, d, data_index, score, run_time, time_find_sol, solved, node_count, root_optimality_gap, final_optimality_gap)

if __name__ == "__main__":
    main()