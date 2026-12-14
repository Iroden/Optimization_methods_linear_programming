import json
from pathlib import Path
import numpy as np

SEED = 10113
BRANCHES = ["Москва", "Санкт-Петербург", "Казань", "Екатеринбург", "Новосибирск", "Краснодар"]


def generate_and_save_data(filepath: Path, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(BRANCHES)

    # Чистая процентная маржа (годовая доходность, доля: 11% - 19%)
    r = np.round(rng.uniform(0.11, 0.19, size=n), 4)
    # Коэффициент кредитного риска (RWA-вес / ожидаемые потери, доля: 0.04 - 0.14)
    rho = np.round(rng.uniform(0.04, 0.14, size=n), 4)
    # Трудоёмкость андеррайтинга (чел.-час на 1 млн руб. кредитов)
    c_ops = np.round(rng.uniform(1.5, 4.5, size=n), 2)
    # Максимальная ёмкость рынка (спрос, млн руб.)
    U = np.round(rng.uniform(180.0, 420.0, size=n), 1)
    # Минимальные обязательства (млн руб.): только для 2 опорных филиалов
    L = np.array([100.0, 80.0, 0.0, 0.0, 0.0, 0.0])

    # Системные лимиты (подбираем так, чтобы ресурсы были реально ограничивающими)
    B = float(np.round(0.60 * np.sum(U), 1))            # Лимит фондирования (млн руб.)
    R_max = float(np.round(0.55 * np.dot(rho, U), 1))   # Лимит риска (млн руб.)
    C_max = float(np.round(0.65 * np.dot(c_ops, U), 1)) # Лимит андеррайтинга (чел.-час)

    data = {
        "meta": {"variant": 13, "seed": seed, "units": {"x": "млн руб.", "Z": "млн руб./год"}},
        "branches": BRANCHES,
        "r": r.tolist(),
        "rho": rho.tolist(),
        "c_ops": c_ops.tolist(),
        "L": L.tolist(),
        "U": U.tolist(),
        "limits": {"B": B, "R_max": R_max, "C_max": C_max},
    }

    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def load_data(filepath: Path) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)