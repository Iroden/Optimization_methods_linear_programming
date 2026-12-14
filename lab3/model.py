import ctypes
import os
import sys
import tempfile
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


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


def solve_supplier_milp(data: dict, relax: bool = False, custom_M: float | None = None, time_limit: float = 5.0) -> dict:
    nI, nJ = int(data["nI"]), int(data["nJ"])
    p1 = np.array(data["p1"], dtype=float)
    p2 = np.array(data["p2"], dtype=float)
    D = np.array(data["D"], dtype=float)
    Q = np.array(data["Q"], dtype=float)
    U = np.array(data["U"], dtype=float)
    K = np.array(data["K"], dtype=float)

    M = U if custom_M is None else np.full((nI, nJ), float(custom_M))
    N_pairs = nI * nJ
    n_vars = 3 * N_pairs

    # Порядок переменных: x1 (N_pairs), x2 (N_pairs), y (N_pairs)
    c = np.concatenate([p1.ravel(), p2.ravel(), np.zeros(N_pairs)])
    integrality = np.zeros(n_vars) if relax else np.concatenate([np.zeros(2 * N_pairs), np.ones(N_pairs)])
    var_bounds = Bounds(lb=np.zeros(n_vars), ub=np.concatenate([Q.ravel(), U.ravel(), np.ones(N_pairs)]))

    rows, lhs, rhs = [], [], []

    # 1. Выполнение спроса по каждому товару
    for j in range(nJ):
        row = np.zeros(n_vars)
        for i in range(nI):
            idx = i * nJ + j
            row[idx] = 1.0
            row[N_pairs + idx] = 1.0
        rows.append(row)
        lhs.append(D[j])
        rhs.append(D[j])

    # 2. Общая мощность каждого поставщика
    for i in range(nI):
        row = np.zeros(n_vars)
        for j in range(nJ):
            idx = i * nJ + j
            row[idx] = 1.0
            row[N_pairs + idx] = 1.0
        rows.append(row)
        lhs.append(-np.inf)
        rhs.append(K[i])

    # 3. Условия переключения режимов (all-units discount)
    for idx in range(N_pairs):
        qi, mi = Q.ravel()[idx], M.ravel()[idx]

        # x1 + Q*y <= Q
        r_a = np.zeros(n_vars)
        r_a[idx] = 1.0
        r_a[2 * N_pairs + idx] = qi
        rows.append(r_a)
        lhs.append(-np.inf)
        rhs.append(qi)

        # x2 - M*y <= 0
        r_b = np.zeros(n_vars)
        r_b[N_pairs + idx] = 1.0
        r_b[2 * N_pairs + idx] = -mi
        rows.append(r_b)
        lhs.append(-np.inf)
        rhs.append(0.0)

        # -x2 + Q*y <= 0  (эквивалент x2 >= Q*y)
        r_c = np.zeros(n_vars)
        r_c[N_pairs + idx] = -1.0
        r_c[2 * N_pairs + idx] = qi
        rows.append(r_c)
        lhs.append(-np.inf)
        rhs.append(0.0)

    constraints = LinearConstraint(np.vstack(rows), lb=np.array(lhs), ub=np.array(rhs))

    t0 = time.perf_counter()
    res, log_text = capture_c_stdout(
        milp,
        c=c,
        integrality=integrality,
        bounds=var_bounds,
        constraints=constraints,
        options={"disp": True, "presolve": True, "time_limit": time_limit},
    )
    elapsed = time.perf_counter() - t0

    x1 = res.x[:N_pairs].reshape((nI, nJ)) if res.x is not None else None
    x2 = res.x[N_pairs : 2 * N_pairs].reshape((nI, nJ)) if res.x is not None else None
    y = res.x[2 * N_pairs :].reshape((nI, nJ)) if res.x is not None else None

    return {
        "success": bool(res.success),
        "status": int(res.status),
        "message": res.message,
        "obj": float(res.fun) if res.fun is not None else None,
        "mip_gap": float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else 0.0,
        "time_sec": elapsed,
        "x1": x1,
        "x2": x2,
        "y": y,
        "log": log_text,
    }