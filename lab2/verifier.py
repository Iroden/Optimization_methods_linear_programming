import numpy as np


def verify_network_solution(data: dict, x: np.ndarray, I: np.ndarray, solver_obj: float, tol: float = 1e-7) -> dict:
    nW, nM, nT = len(data["warehouses"]), len(data["stores"]), len(data["periods"])
    c = np.array(data["c"], dtype=float)
    h = np.array(data["h"], dtype=float)
    S = np.array(data["S"], dtype=float)
    D = np.array(data["D"], dtype=float)
    U = np.array(data["U"], dtype=float)
    V = np.array(data["V"], dtype=float)

    # Пересчёт целевой функции
    calc_obj = float(np.sum(x * c[None, :, :]) + np.sum(I * h[None, :]))
    obj_diff = abs(calc_obj - solver_obj)

    # Баланс в вершинах складов
    max_w_err = 0.0
    for t in range(nT):
        for i in range(nW):
            prev_I = I[t - 1, i] if t > 0 else 0.0
            inflow = prev_I + S[i, t]
            outflow = float(np.sum(x[t, i, :])) + I[t, i]
            max_w_err = max(max_w_err, abs(inflow - outflow))

    # Баланс в вершинах магазинов
    max_m_err = 0.0
    for t in range(nT):
        for j in range(nM):
            inflow = float(np.sum(x[t, :, j]))
            max_m_err = max(max_m_err, abs(inflow - D[j, t]))

    # Границы на дугах
    viol_x_low = float(np.max(np.maximum(0.0, -x)))
    viol_x_up = float(np.max(np.maximum(0.0, x - U[None, :, :])))
    viol_I_low = float(np.max(np.maximum(0.0, -I)))
    viol_I_up = float(np.max(np.maximum(0.0, I - V[None, :])))

    is_feasible = all(
        v <= tol for v in [obj_diff, max_w_err, max_m_err, viol_x_low, viol_x_up, viol_I_low, viol_I_up]
    )

    return {
        "is_feasible": is_feasible,
        "calc_obj": calc_obj,
        "obj_diff": obj_diff,
        "max_warehouse_balance_err": max_w_err,
        "max_store_balance_err": max_m_err,
        "max_bound_viol": max(viol_x_low, viol_x_up, viol_I_low, viol_I_up),
    }