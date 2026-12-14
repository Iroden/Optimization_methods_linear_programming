import numpy as np
from scipy.optimize import linprog


def run_elastic_filter(data: dict) -> dict:
    """
    Находит минимальное нормированное ослабление ограничений (s >= 0),
    восстанавливающее допустимость несовместимой ЛП-задачи.
    Переменные: [x_1..x_n, s_B, s_R, s_C, s_L1..s_Ln]
    """
    n = len(data["branches"])
    rho = np.array(data["rho"], dtype=float)
    c_ops = np.array(data["c_ops"], dtype=float)
    L = np.array(data["L"], dtype=float)
    U = np.array(data["U"], dtype=float)

    B = float(data["limits"]["B"])
    R_max = float(data["limits"]["R_max"])
    C_max = float(data["limits"]["C_max"])

    # Вектор весов в целевой функции (нормируем на правые части для сопоставимости)
    c_obj = np.zeros(n + 3 + n)
    c_obj[n] = 1.0 / max(B, 1.0)            # штраф за s_B
    c_obj[n + 1] = 1.0 / max(R_max, 1.0)    # штраф за s_R
    c_obj[n + 2] = 1.0 / max(C_max, 1.0)    # штраф за s_C
    for i in range(n):
        c_obj[n + 3 + i] = 1.0 / max(L[i], 1.0)  # штраф за s_Li

    # Матрица ограничений A_ub * y <= b_ub
    rows = []
    rhs = []

    # 1. sum(x) - s_B <= B
    row_B = np.zeros(n + 3 + n)
    row_B[:n] = 1.0
    row_B[n] = -1.0
    rows.append(row_B)
    rhs.append(B)

    # 2. rho @ x - s_R <= R_max
    row_R = np.zeros(n + 3 + n)
    row_R[:n] = rho
    row_R[n + 1] = -1.0
    rows.append(row_R)
    rhs.append(R_max)

    # 3. c_ops @ x - s_C <= C_max
    row_C = np.zeros(n + 3 + n)
    row_C[:n] = c_ops
    row_C[n + 2] = -1.0
    rows.append(row_C)
    rhs.append(C_max)

    # 4. -x_i - s_Li <= -L_i  (эквивалент x_i + s_Li >= L_i)
    for i in range(n):
        row_L = np.zeros(n + 3 + n)
        row_L[i] = -1.0
        row_L[n + 3 + i] = -1.0
        rows.append(row_L)
        rhs.append(-L[i])

    A_ub = np.vstack(rows)
    b_ub = np.array(rhs, dtype=float)

    bounds = [(0.0, float(U[i])) for i in range(n)] + [(0.0, None)] * (3 + n)

    res = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    s_B, s_R, s_C = res.x[n], res.x[n + 1], res.x[n + 2]
    s_L = res.x[n + 3 :]

    return {
        "success": bool(res.success),
        "total_norm_violation": float(res.fun),
        "relaxations": {
            "s_B (млн руб.)": float(s_B),
            "s_R (млн руб.)": float(s_R),
            "s_C (чел.-час)": float(s_C),
            "s_L (по филиалам, млн руб.)": {
                data["branches"][i]: float(s_L[i]) for i in range(n) if s_L[i] > 1e-7
            },
        },
    }