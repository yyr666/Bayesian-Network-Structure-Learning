import os
from pathlib import Path

import numpy as np


def _parse_bn_instance_from_save_path(save_path_1: str):
    """
    Recover (data_type, n, N, d_str, data_index) from save_path_1 =
    <save_path>_results.txt where save_path ends with BnP_<type>_<n>_<N>_<d>_<index>.
    d_str is the exact substring used in GI_mtx_* filenames (e.g. '0.5', '1', '1.5').
    """
    suffix = "_results.txt"
    if not save_path_1.endswith(suffix):
        return None
    base = save_path_1[: -len(suffix)]
    name = os.path.basename(base)
    prefix = "BnP_"
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix) :]  # e.g. C_10_5000_1_0
    parts = rest.split("_", 1)
    if len(parts) != 2:
        return None
    data_type, tail = parts[0], parts[1]  # tail: 10_5000_1_0 or 10_5000_0.5_0
    segs = tail.split("_")
    if len(segs) < 4:
        return None
    n = int(segs[0])
    N = int(segs[1])
    data_index = int(segs[-1])
    d_str = "_".join(segs[2:-1])
    return data_type, n, N, d_str, data_index


def _gi_matrix_path(data_type, n, N, d_str, data_index):
    root = Path(__file__).resolve().parent
    fname = f"GI_mtx_{data_type}_{n}_{N}_{d_str}_{data_index}.txt"
    return root / "GOBNILP_results" / fname


def _row_already_in_K(K_i: np.ndarray, row: np.ndarray) -> bool:
    if K_i.size == 0:
        return False
    return np.any(np.all(np.isclose(K_i, row.reshape(1, -1)), axis=1))


def apply_gobnilp_gi_warm_start(bnp) -> None:
    """
    Load GOBNILP-exported GI adjacency matrix for this instance, transpose it so row i
    is the parent-indicator vector for node i, and append each row to bnp.K[i] if new.
    Expects bnp.K to already be initialized (e.g. after diving heuristic).
    """
    parsed = _parse_bn_instance_from_save_path(bnp.save_path_1)
    if parsed is None:
        print(
            "warm_start: could not parse instance from save_path_1; "
            "skip GI warm start (expected ...BnP_<C|D>_<n>_<N>_<d>_<index>_results.txt)."
        )
        return
    data_type, n, N, d_str, data_index = parsed
    if bnp.data.data_type != data_type or bnp.data.n != n or bnp.data.ndata != N:
        print(
            "warm_start: parsed instance does not match loaded data; skip GI warm start."
        )
        return

    path = _gi_matrix_path(data_type, n, N, d_str, data_index)
    if not path.is_file():
        print(f"warm_start: GI file not found: {path}; skip.")
        return

    adj = np.loadtxt(path, dtype=float)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        print(f"warm_start: expected square GI matrix from {path}; skip.")
        return
    if adj.shape[0] != n:
        print(
            f"warm_start: GI matrix size {adj.shape[0]} != n={n}; skip."
        )
        return

    # The GI matrix supplies extra candidate columns. The master still selects and scores the families.
    mtx_t = adj.T
    for i in range(n):
        row = mtx_t[i].copy()
        row[i] = 0.0
        if _row_already_in_K(bnp.K[i], row):
            continue
        bnp.K[i] = np.vstack((bnp.K[i], row.reshape(1, -1)))
