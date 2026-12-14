import numpy as np


def run_greedy_heuristic(data: dict) -> dict:
    nW, nM, nT = len(data["warehouses"]), len(data["stores"]), len(data["periods"])
    c = np.array(data["c"], dtype=float)
    h = np.array(data["h"], dtype=float)
    S = np.array(data["S"], dtype=float)
    D = np.array(data["D"], dtype=float)
    U = np.array(data["U"], dtype=float)
    V = np.array(data["V"], dtype=float)

    x = np.zeros((nT, nW, nM))
    I = np.zeros((nT, nW))
    pairs = sorted([(c[i, j], i, j) for i in range(nW) for j in range(nM)])

    unmet_demand = 0.0
    storage_overflow = 0.0

    for t in range(nT):
        avail = (I[t - 1] if t > 0 else np.zeros(nW)) + S[:, t]
        rem_D = D[:, t].copy()

        for _, i, j in pairs:
            if avail[i] <= 1e-9 or rem_D[j] <= 1e-9:
                continue
            ship = min(avail[i], rem_D[j], U[i, j])
            x[t, i, j] = ship
            avail[i] -= ship
            rem_D[j] -= ship

        unmet_demand += float(np.sum(rem_D))
        I[t] = avail
        storage_overflow += float(np.sum(np.maximum(0.0, I[t] - V)))

    cost = float(np.sum(x * c[None, :, :]) + np.sum(I * h[None, :]))
    return {
        "cost": cost,
        "feasible": (unmet_demand < 1e-6 and storage_overflow < 1e-6),
        "unmet_demand": unmet_demand,
        "storage_overflow": storage_overflow,
    }