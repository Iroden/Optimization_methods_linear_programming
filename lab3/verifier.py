import numpy as np


def verify_milp_solution(data: dict, x1: np.ndarray, x2: np.ndarray, y: np.ndarray, solver_obj: float, tol: float = 1e-7) -> dict:
    p1 = np.array(data["p1"], dtype=float)
    p2 = np.array(data["p2"], dtype=float)
    D = np.array(data["D"], dtype=float)
    Q = np.array(data["Q"], dtype=float)
    U = np.array(data["U"], dtype=float)
    K = np.array(data["K"], dtype=float)

    calc_obj = float(np.sum(p1 * x1 + p2 * x2))
    obj_diff = abs(calc_obj - solver_obj)

    # Целочисленность y
    y_round = np.round(y)
    int_viol = float(np.max(np.abs(y - y_round)))

    # Спрос и мощности
    total_x = x1 + x2
    demand_err = float(np.max(np.abs(np.sum(total_x, axis=0) - D)))
    cap_viol = float(np.max(np.maximum(0.0, np.sum(total_x, axis=1) - K)))

    # Связки big-M и пороги скидок
    sw_a = float(np.max(np.maximum(0.0, x1 - Q * (1.0 - y_round))))
    sw_b = float(np.max(np.maximum(0.0, x2 - U * y_round)))
    sw_c = float(np.max(np.maximum(0.0, Q * y_round - x2)))
    neg_viol = float(np.max(np.maximum(0.0, -np.minimum(x1, x2))))

    is_feasible = all(v <= tol for v in [obj_diff, int_viol, demand_err, cap_viol, sw_a, sw_b, sw_c, neg_viol])

    return {
        "is_feasible": is_feasible,
        "calc_obj": calc_obj,
        "obj_diff": obj_diff,
        "int_viol": int_viol,
        "demand_err": demand_err,
        "cap_viol": cap_viol,
        "switching_viol": max(sw_a, sw_b, sw_c),
    }