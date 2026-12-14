import numpy as np


def verify_solution(data: dict, x: np.ndarray, solver_obj: float, tol: float = 1e-7) -> dict:
    r = np.array(data["r"], dtype=float)
    rho = np.array(data["rho"], dtype=float)
    c_ops = np.array(data["c_ops"], dtype=float)
    L = np.array(data["L"], dtype=float)
    U = np.array(data["U"], dtype=float)

    B = float(data["limits"]["B"])
    R_max = float(data["limits"]["R_max"])
    C_max = float(data["limits"]["C_max"])

    # Пересчёт целевой функции
    calc_obj = float(np.dot(r, x))
    obj_diff = abs(calc_obj - solver_obj)

    # Невязки ресурсных ограничений (должны быть <= tol)
    res_B = float(np.sum(x) - B)
    res_R = float(np.dot(rho, x) - R_max)
    res_C = float(np.dot(c_ops, x) - C_max)

    # Невязки границ
    viol_L = float(np.max(np.maximum(0.0, L - x)))
    viol_U = float(np.max(np.maximum(0.0, x - U)))

    is_feasible = (
        res_B <= tol
        and res_R <= tol
        and res_C <= tol
        and viol_L <= tol
        and viol_U <= tol
        and obj_diff <= tol
    )

    return {
        "is_feasible": is_feasible,
        "calc_obj": calc_obj,
        "solver_obj": solver_obj,
        "obj_diff": obj_diff,
        "usage": {"B": float(np.sum(x)), "R": float(np.dot(rho, x)), "C": float(np.dot(c_ops, x))},
        "residuals": {"B": res_B, "R": res_R, "C": res_C, "L_max_viol": viol_L, "U_max_viol": viol_U},
    }