import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_gen import generate_instance, SEED
from model import solve_supplier_milp
from verifier import verify_milp_solution


def run_scenarios(base_data: dict) -> pd.DataFrame:
    # 1. Базовый сценарий
    r_base = solve_supplier_milp(base_data)
    v_base = verify_milp_solution(base_data, r_base["x1"], r_base["x2"], r_base["y"], r_base["obj"])

    # 2. Дефицитный сценарий: сокращение мощностей поставщиков на 28%
    def_data = copy.deepcopy(base_data)
    def_data["K"] = np.round(np.array(def_data["K"]) * 0.72, 1).tolist()
    r_def = solve_supplier_milp(def_data)
    v_def = verify_milp_solution(def_data, r_def["x1"], r_def["x2"], r_def["y"], r_def["obj"])

    # 3. Стрессовый сценарий: спрос +25% и мощности -35%
    stress_data = copy.deepcopy(base_data)
    stress_data["K"] = np.round(np.array(stress_data["K"]) * 0.65, 1).tolist()
    stress_data["D"] = np.round(np.array(stress_data["D"]) * 1.25, 1).tolist()
    r_stress = solve_supplier_milp(stress_data)
    v_stress = (
        verify_milp_solution(stress_data, r_stress["x1"], r_stress["x2"], r_stress["y"], r_stress["obj"])
        if r_stress["success"]
        else {"is_feasible": False}
    )

    def fmt_pairs(y_mat):
        if y_mat is None:
            return "—"
        pairs = [f"П{i+1}-Т{j+1}" for i in range(y_mat.shape[0]) for j in range(y_mat.shape[1]) if round(y_mat[i, j]) == 1]
        return ", ".join(pairs)

    return pd.DataFrame([
        {
            "Сценарий": "Базовый",
            "Статус": r_base["message"],
            "Затраты_тыс_руб": round(r_base["obj"], 2),
            "Число_скидок_y": int(np.sum(np.round(r_base["y"]))),
            "Активные_оптовые_пары": fmt_pairs(r_base["y"]),
            "Проверка_NumPy": v_base["is_feasible"],
        },
        {
            "Сценарий": "Дефицитный (-28% мощности)",
            "Статус": r_def["message"],
            "Затраты_тыс_руб": round(r_def["obj"], 2),
            "Число_скидок_y": int(np.sum(np.round(r_def["y"]))),
            "Активные_оптовые_пары": fmt_pairs(r_def["y"]),
            "Проверка_NumPy": v_def["is_feasible"],
        },
        {
            "Сценарий": "Стрессовый (+25% спрос, -35% мощн.)",
            "Статус": r_stress["message"],
            "Затраты_тыс_руб": round(r_stress["obj"], 2) if r_stress["success"] else None,
            "Число_скидок_y": int(np.sum(np.round(r_stress["y"]))) if r_stress["success"] else 0,
            "Активные_оптовые_пары": fmt_pairs(r_stress["y"]),
            "Проверка_NumPy": v_stress["is_feasible"],
        },
    ])


def run_scaling_experiment(plot_path: Path) -> pd.DataFrame:
    sizes = [(5, 4), (12, 8), (25, 12), (45, 15)]
    records = []
    for nI, nJ in sizes:
        inst = generate_instance(nI=nI, nJ=nJ, seed=SEED)
        res = solve_supplier_milp(inst, time_limit=2.0)
        records.append({
            "Масштаб": f"{nI}x{nJ}",
            "Бинарных_переменных": nI * nJ,
            "Время_сек": round(res["time_sec"], 4),
            "Зазор_MIP_проц": round(res["mip_gap"] * 100, 4),
            "Затраты": round(res["obj"], 2),
        })

    df = pd.DataFrame(records)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(df["Бинарных_переменных"], df["Время_сек"], marker="o", color="#4C78A8", linewidth=2, label="Время решения (сек)")
    ax1.set_xlabel("Число бинарных переменных (I × J)")
    ax1.set_ylabel("Время решения (сек)", color="#4C78A8")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(df["Бинарных_переменных"], df["Зазор_MIP_проц"], marker="s", linestyle="--", color="#E45756", label="MIP gap (%)")
    ax2.set_ylabel("Зазор ветвления (%)", color="#E45756")

    plt.title("Зависимость времени решения MILP и зазора от числа бинарных переменных")
    fig.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    return df


def run_big_m_experiment(base_data: dict) -> pd.DataFrame:
    records = []
    for label, m_val in [("Обоснованный (M = U_ij)", None), ("Завышенный (M = 1e7)", 1e7), ("Экстремальный (M = 1e10)", 1e10)]:
        r_milp = solve_supplier_milp(base_data, relax=False, custom_M=m_val)
        r_lp = solve_supplier_milp(base_data, relax=True, custom_M=m_val)
        gap = (r_milp["obj"] - r_lp["obj"]) / r_milp["obj"] * 100.0
        records.append({
            "Вариант_big_M": label,
            "LP_релаксация": round(r_lp["obj"], 4),
            "MILP_оптимум": round(r_milp["obj"], 6),
            "Интегральный_зазор_проц": round(gap, 2),
            "Время_мс": round(r_milp["time_sec"] * 1000, 2),
        })
    return pd.DataFrame(records)