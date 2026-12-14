import numpy as np
from scipy.optimize import linprog


def solve_dual(data: dict) -> dict:
    nW, nM, nT = len(data["warehouses"]), len(data["stores"]), len(data["periods"])
    c = np.array(data["c"], dtype=float)
    h = np.array(data["h"], dtype=float)
    S = np.array(data["S"], dtype=float)
    D = np.array(data["D"], dtype=float)
    U = np.array(data["U"], dtype=float)
    V = np.array(data["V"], dtype=float)

    # Переменные: pi[t,i] (12), lam[t,j] (16), alpha[t,i,j] (48), beta[t,i] (12) -> всего 88
    n_pi = nT * nW
    n_lam = nT * nM
    n_alpha = nT * nW * nM
    n_beta = nT * nW
    n_vars = n_pi + n_lam + n_alpha + n_beta

    def idx_pi(t, i): return t * nW + i
    def idx_lam(t, j): return n_pi + t * nM + j
    def idx_alpha(t, i, j): return n_pi + n_lam + (t * nW + i) * nM + j
    def idx_beta(t, i): return n_pi + n_lam + n_alpha + t * nW + i

    # Максимизируем W -> в linprog передаём -W
    c_obj = np.zeros(n_vars)
    bounds = []

    for t in range(nT):
        for i in range(nW):
            c_obj[idx_pi(t, i)] = -S[i, t]
            bounds.append((None, None))  # свободные потенциалы

    for t in range(nT):
        for j in range(nM):
            c_obj[idx_lam(t, j)] = -D[j, t]
            bounds.append((None, None))  # свободные потенциалы

    for t in range(nT):
        for i in range(nW):
            for j in range(nM):
                c_obj[idx_alpha(t, i, j)] = U[i, j]  # -(-U * alpha) = +U
                bounds.append((0.0, None))

    for t in range(nT):
        for i in range(nW):
            c_obj[idx_beta(t, i)] = V[i]
            bounds.append((0.0, None))

    rows_ub, rhs_ub = [], []

    # 1. pi[t,i] + lam[t,j] - alpha[t,i,j] <= c[i,j]
    for t in range(nT):
        for i in range(nW):
            for j in range(nM):
                row = np.zeros(n_vars)
                row[idx_pi(t, i)] = 1.0
                row[idx_lam(t, j)] = 1.0
                row[idx_alpha(t, i, j)] = -1.0
                rows_ub.append(row)
                rhs_ub.append(c[i, j])

    # 2. pi[t,i] - pi[t+1,i] - beta[t,i] <= h[i]
    for t in range(nT):
        for i in range(nW):
            row = np.zeros(n_vars)
            row[idx_pi(t, i)] = 1.0
            if t + 1 < nT:
                row[idx_pi(t + 1, i)] = -1.0
            row[idx_beta(t, i)] = -1.0
            rows_ub.append(row)
            rhs_ub.append(h[i])

    res = linprog(c=c_obj, A_ub=np.vstack(rows_ub), b_ub=np.array(rhs_ub), bounds=bounds, method="highs-ds")
    return {
        "success": bool(res.success),
        "status": int(res.status),
        "message": res.message,
        "dual_obj": float(-res.fun) if res.success else None,
        "nit": int(res.nit),
    }