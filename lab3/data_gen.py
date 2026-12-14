import json
from pathlib import Path
import numpy as np

SEED = 10113
SUPPLIERS = ["Поставщик-1", "Поставщик-2", "Поставщик-3", "Поставщик-4", "Поставщик-5"]
GOODS = ["Товар-А", "Товар-Б", "Товар-В", "Товар-Г"]


def generate_instance(nI: int = 5, nJ: int = 4, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    p1 = np.round(rng.uniform(15.0, 30.0, size=(nI, nJ)), 2)
    disc = rng.uniform(0.15, 0.30, size=(nI, nJ))
    p2 = np.round(p1 * (1.0 - disc), 2)
    D = np.round(rng.uniform(70.0, 130.0, size=nJ), 1)
    Q = np.round(rng.uniform(30.0, 55.0, size=(nI, nJ)), 1)
    U = np.round(Q + rng.uniform(40.0, 80.0, size=(nI, nJ)), 1)
    total_D = float(np.sum(D))
    K = np.round(rng.uniform(0.32 * total_D, 0.48 * total_D, size=nI), 1)

    suppliers = SUPPLIERS if nI == len(SUPPLIERS) else [f"Поставщик-{i+1}" for i in range(nI)]
    goods = GOODS if nJ == len(GOODS) else [f"Товар-{j+1}" for j in range(nJ)]

    return {
        "meta": {"variant": 13, "lab": 3, "seed": seed, "units": {"qty": "т", "cost": "тыс. руб."}},
        "nI": nI,
        "nJ": nJ,
        "suppliers": suppliers,
        "goods": goods,
        "p1": p1.tolist(),
        "p2": p2.tolist(),
        "D": D.tolist(),
        "Q": Q.tolist(),
        "U": U.tolist(),
        "K": K.tolist(),
    }


def save_data(data: dict, filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_data(filepath: Path) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)