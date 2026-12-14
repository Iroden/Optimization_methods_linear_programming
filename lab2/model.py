import ctypes
import os
import sys
import tempfile
import numpy as np
from scipy.optimize import linprog


def _flush_c_stdout():
    sys.stdout.flush()
    try:
        if os.name == "nt":
            ctypes.cdll.msvcrt.fflush(None)
        else:
            ctypes.CDLL(None).fflush(None)
    except Exception:
        pass


def capture_c_stdout(func, *args, **kwargs):
    _flush_c_stdout()
    stdout_fd = 1
    saved_fd = os.dup(stdout_fd)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), stdout_fd)
        try:
            res = func(*args, **kwargs)
            _flush_c_stdout()
        finally:
            os.dup2(saved_fd, stdout_fd)
            os.close(saved_fd)
        tmp.seek(0)
        log_text = tmp.read().decode("utf-8", errors="replace")
    return res, log_text


def idx_x(i: int, j: int, t: int, nW: int, nM: int) -> int:
    return (t * nW + i) * nM + j


def idx_I(i: int, t: int, nW: int, nM: int, nT: int) -> int:
    return nW * nM * nT + t * nW + i


def build_primal(data: dict):
    nW, nM, nT = len(data["warehouses"]), len(data["stores"]), len(data["periods"])
    c = np.array(data["c"], dtype=float)
    h = np.array(data["h"], dtype=float)
    S = np.array(data["S"], dtype=float)
    D = np.array(data["D"], dtype=float)
    U = np.array(data["U"], dtype=float)
    V = np.array(data["V"], dtype=float)

    n_vars = nW * nM * nT + nW * nT
    c_obj = np.zeros(n_vars)
    bounds = []

    for t in range(nT):
        for i in range(nW):
            for j in range(nM):
                c_obj[idx_x(i, j, t, nW, nM)] = c[i, j]
                bounds.append((0.0, float(U[i, j])))

    for t in range(nT):
        for i in range(nW):
            c_obj[idx_I(i, t, nW, nM, nT)] = h[i]
            bounds.append((0.0, float(V[i])))

    rows_eq, rhs_eq = [], []

    # 1. Баланс на складах: sum_j x[i,j,t] + I[i,t] - I[i,t-1] = S[i,t]
    for t in range(nT):
        for i in range(nW):
            row = np.zeros(n_vars)
            for j in range(nM):
                row[idx_x(i, j, t, nW, nM)] = 1.0
            row[idx_I(i, t, nW, nM, nT)] = 1.0
            if t > 0:
                row[idx_I(i, t - 1, nW, nM, nT)] = -1.0
            rows_eq.append(row)
            rhs_eq.append(S[i, t])

    # 2. Баланс в магазинах: sum_i x[i,j,t] = D[j,t]
    for t in range(nT):
        for j in range(nM):
            row = np.zeros(n_vars)
            for i in range(nW):
                row[idx_x(i, j, t, nW, nM)] = 1.0
            rows_eq.append(row)
            rhs_eq.append(D[j, t])

    return c_obj, np.vstack(rows_eq), np.array(rhs_eq, dtype=float), bounds


def solve_primal(data: dict, method: str = "highs-ds") -> dict:
    c_obj, A_eq, b_eq, bounds = build_primal(data)
    res, log_text = capture_c_stdout(
        linprog,
        c=c_obj,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
        options={"disp": True, "presolve": True},
    )

    nW, nM, nT = len(data["warehouses"]), len(data["stores"]), len(data["periods"])
    x_sol = res.x[: nW * nM * nT].reshape((nT, nW, nM)) if res.success else None
    I_sol = res.x[nW * nM * nT :].reshape((nT, nW)) if res.success else None

    return {
        "success": bool(res.success),
        "status": int(res.status),
        "message": res.message,
        "obj": float(res.fun) if res.success else None,
        "nit": int(res.nit),
        "raw_x": res.x,
        "x": x_sol,
        "I": I_sol,
        "eq_marginals": res.eqlin.marginals if (res.success and res.eqlin is not None) else None,
        "upper_marginals": res.upper.marginals if (res.success and res.upper is not None) else None,
        "log": log_text,
    }