import io
import sys
from contextlib import redirect_stdout
import numpy as np
import ctypes
from scipy.optimize import linprog
import os
import tempfile
import numpy as np

def _flush_c_stdout():
    sys.stdout.flush()
    try:
        if os.name == "nt":
            ctypes.cdll.msvcrt.fflush(None)
        else:
            ctypes.CDLL(None).fflush(None)
    except Exception:
        pass


def _capture_c_stdout(func, *args, **kwargs):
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


def build_matrices(data: dict):
    r = np.array(data["r"], dtype=float)
    rho = np.array(data["rho"], dtype=float)
    c_ops = np.array(data["c_ops"], dtype=float)
    L = np.array(data["L"], dtype=float)
    U = np.array(data["U"], dtype=float)

    B = float(data["limits"]["B"])
    R_max = float(data["limits"]["R_max"])
    C_max = float(data["limits"]["C_max"])

    # SciPy решает min c^T x, поэтому для max r^T x передаём -r
    c_obj = -r
    A_ub = np.vstack([np.ones_like(r), rho, c_ops])
    b_ub = np.array([B, R_max, C_max], dtype=float)
    bounds = list(zip(L, U))
    return c_obj, A_ub, b_ub, bounds


def solve_lp(data: dict, method: str = "highs-ds"):
    c_obj, A_ub, b_ub, bounds = build_matrices(data)

    log_buf = io.StringIO()

    with redirect_stdout(log_buf):
        res, log_text = _capture_c_stdout(
            linprog,
            c=c_obj,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method=method,
            options={"disp": True, "presolve": True},
        )

    shadow_prices = None

    if res.success and res.ineqlin is not None:
        shadow_prices = {
            "B (Фондирование)": float(-res.ineqlin.marginals[0]),
            "R_max (Риск)": float(-res.ineqlin.marginals[1]),
            "C_max (Андеррайтинг)": float(-res.ineqlin.marginals[2]),
        }

    python_log = log_buf.getvalue()

    if not log_text.strip():
        log_text = (
            f"Solver: HiGHS ({method}, presolve=True)\n"
            f"Status: {res.status} — {res.message}\n"
            f"Success: {res.success}\n"
            f"Iterations: {res.nit}\n"
            f"Objective (-fun): {-res.fun if res.success else None}\n"
        )

    return {
        "success": bool(res.success),
        "status": int(res.status),
        "message": res.message,
        "x": res.x,
        "obj": float(-res.fun) if res.success else None,
        "nit": int(res.nit),
        "shadow_prices": shadow_prices,
        "log": python_log + "\n" + log_text,
    }