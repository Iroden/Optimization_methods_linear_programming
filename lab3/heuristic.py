import time
import numpy as np
from verifier import verify_milp_solution


def run_greedy_heuristic(data: dict) -> dict:
    """
    Жадная эвристика: по каждому товару j выбирает поставщика с минимальной
    эффективной ценой (с учётом порога скидки Q_ij и остатка лимита U_ij).
    """
    t0 = time.perf_counter()
    nI, nJ = int(data["nI"]), int(data["nJ"])
    p1 = np.array(data["p1"], dtype=float)
    p2 = np.array(data["p2"], dtype=float)
    D = np.array(data["D"], dtype=float)
    Q = np.array(data["Q"], dtype=float)
    U = np.array(data["U"], dtype=float)
    K = np.array(data["K"], dtype=float)

    x1 = np.zeros((nI, nJ))
    x2 = np.zeros((nI, nJ))
    y = np.zeros((nI, nJ))
    rem_K = K.copy()
    rem_U = U.copy()
    unmet = 0.0

    for j in range(nJ):
        rem_D = float(D[j])
        while rem_D > 1e-7:
            best_i = -1
            best_price = np.inf
            best_qty = 0.0
            best_is_disc = False

            for i in range(nI):
                already = x1[i, j] + x2[i, j]
                max_avail = min(rem_K[i], rem_D, rem_U[i, j])
                if max_avail <= 1e-7:
                    continue
                total_if_max = already + max_avail
                if total_if_max >= Q[i, j] - 1e-7:
                    prev_cost = p2[i, j] * x2[i, j] + p1[i, j] * x1[i, j]
                    new_cost = p2[i, j] * total_if_max
                    eff_price = (new_cost - prev_cost) / max_avail
                    qty, is_disc = max_avail, True
                else:
                    eff_price = p1[i, j]
                    qty, is_disc = max_avail, False

                if eff_price < best_price:
                    best_price, best_i, best_qty, best_is_disc = eff_price, i, qty, is_disc

            if best_i == -1:
                unmet += rem_D
                break

            if best_is_disc:
                x2[best_i, j] += x1[best_i, j] + best_qty
                x1[best_i, j] = 0.0
                y[best_i, j] = 1.0
            else:
                x1[best_i, j] += best_qty

            rem_K[best_i] -= best_qty
            rem_U[best_i, j] -= best_qty
            rem_D -= best_qty

    elapsed = time.perf_counter() - t0
    cost = float(np.sum(p1 * x1 + p2 * x2))
    ver = verify_milp_solution(data, x1, x2, y, cost)

    return {
        "cost": cost,
        "feasible": bool(unmet < 1e-6 and ver["is_feasible"]),
        "unmet_demand": unmet,
        "time_sec": elapsed,
        "active_discounts": int(np.sum(y)),
    }