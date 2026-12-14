import json
from pathlib import Path
import numpy as np

SEED = 10113
WAREHOUSES = ["Склад-А", "Склад-Б", "Склад-В"]
STORES = ["Магазин-1", "Магазин-2", "Магазин-3", "Магазин-4"]
PERIODS = [1, 2, 3, 4]


def generate_and_save_data(filepath: Path, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    nW, nM, nT = len(WAREHOUSES), len(STORES), len(PERIODS)

    # Стоимость перевозки c[i, j] (тыс. руб./т) и хранения h[i] (тыс. руб./т за период)
    c = np.round(rng.uniform(4.0, 14.0, size=(nW, nM)), 2)
    h = np.round(rng.uniform(1.2, 2.8, size=nW), 2)

    # Спрос D[j, t] (тонн) с сезонным пиком в 3-4 периоде
    base_D = rng.uniform(35.0, 65.0, size=(nM, nT))
    season = np.array([0.80, 0.95, 1.25, 1.15])
    D = np.round(base_D * season[None, :], 1)

    # Поступления S[i, t] (тонн): опережающие в 1-2 периодах для формирования запасов
    total_D_per_t = D.sum(axis=0)
    supply_profile = np.array([1.35, 1.25, 0.90, 1.05])
    S = np.zeros((nW, nT))
    for t in range(nT):
        shares = rng.dirichlet([2.0, 2.0, 2.0])
        S[:, t] = np.round(total_D_per_t[t] * supply_profile[t] * shares, 1)

    # Пропускные способности маршрутов U[i, j] (т/период) и вместимость складов V[i] (т)
    U = np.round(rng.uniform(35.0, 55.0, size=(nW, nM)), 1)
    V = np.round(rng.uniform(45.0, 75.0, size=nW), 1)

    data = {
        "meta": {"variant": 13, "lab": 2, "seed": seed, "units": {"flow": "т", "cost": "тыс. руб."}},
        "warehouses": WAREHOUSES,
        "stores": STORES,
        "periods": PERIODS,
        "c": c.tolist(),
        "h": h.tolist(),
        "S": S.tolist(),
        "D": D.tolist(),
        "U": U.tolist(),
        "V": V.tolist(),
    }

    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def load_data(filepath: Path) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)