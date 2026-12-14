import copy
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from data_gen import generate_and_save_data, load_data
from model import solve_lp
from verifier import verify_solution
from elastic_filter import run_elastic_filter

DATA_PATH = Path("data/variant13_data.json")
OUT_DIR = Path("outputs")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_and_save_data(DATA_PATH)
    base_data = load_data(DATA_PATH)

    # 1. Базовый сценарий
    res_base = solve_lp(base_data)
    ver_base = verify_solution(base_data, res_base["x"], res_base["obj"])

    # Сохраняем лог солвера
    (OUT_DIR / "solver_base.log").write_text(res_base["log"], encoding="utf-8")

    # Сохраняем таблицу решения (CSV)
    df_sol = pd.DataFrame({
        "Филиал": base_data["branches"],
        "Доходность_r": base_data["r"],
        "Риск_rho": base_data["rho"],
        "Андеррайтинг_c": base_data["c_ops"],
        "Мин_L": base_data["L"],
        "Макс_U": base_data["U"],
        "Оптимум_x": res_base["x"].round(4),
    })
    df_sol.to_csv(OUT_DIR / "solution_base.csv", index=False)

    # 2. Дефицитный сценарий: лимит фондирования B уменьшен на 20%
    deficit_data = copy.deepcopy(base_data)
    delta_B = -0.20 * base_data["limits"]["B"]
    deficit_data["limits"]["B"] = round(base_data["limits"]["B"] + delta_B, 2)
    res_def = solve_lp(deficit_data)
    ver_def = verify_solution(deficit_data, res_def["x"], res_def["obj"])

    # Прогноз по теневой цене vs факт
    shadow_B = res_base["shadow_prices"]["B (Фондирование)"]
    predicted_delta_Z = shadow_B * delta_B
    actual_delta_Z = res_def["obj"] - res_base["obj"]

    # 3. Стрессовый сценарий: резкое сокращение лимитов + рост обязательств -> Infeasible
    stress_data = copy.deepcopy(base_data)
    stress_data["limits"]["B"] = round(0.25 * base_data["limits"]["B"], 2)
    stress_data["limits"]["R_max"] = round(0.25 * base_data["limits"]["R_max"], 2)
    stress_data["L"] = [150.0, 120.0, 50.0, 50.0, 0.0, 0.0]
    res_stress = solve_lp(stress_data)
    (OUT_DIR / "solver_stress.log").write_text(res_stress["log"], encoding="utf-8")

    # Задание со звёздочкой: Эластичный фильтр при несовместимости
    ef_res = run_elastic_filter(stress_data) if not res_stress["success"] else None

    # Сводная таблица сценариев (CSV)
    df_scen = pd.DataFrame([
        {
            "Сценарий": "Базовый",
            "Статус": res_base["message"],
            "Доход_Z": round(res_base["obj"], 4),
            "Проверка_NumPy": ver_base["is_feasible"],
            "Итерации": res_base["nit"],
        },
        {
            "Сценарий": "Дефицитный (-20% B)",
            "Статус": res_def["message"],
            "Доход_Z": round(res_def["obj"], 4),
            "Проверка_NumPy": ver_def["is_feasible"],
            "Итерации": res_def["nit"],
        },
        {
            "Сценарий": "Стрессовый",
            "Статус": res_stress["message"],
            "Доход_Z": None,
            "Проверка_NumPy": False,
            "Итерации": res_stress["nit"],
        },
    ])
    df_scen.to_csv(OUT_DIR / "scenarios.csv", index=False)

    # График сравнения планов (Базовый vs Дефицитный)
    fig, ax = plt.subplots(figsize=(9, 5))
    idx = range(len(base_data["branches"]))
    width = 0.35
    ax.bar([i - width / 2 for i in idx], res_base["x"], width, label="Базовый")
    ax.bar([i + width / 2 for i in idx], res_def["x"], width, label="Дефицитный (-20% B)")
    ax.set_xticks(list(idx))
    ax.set_xticklabels(base_data["branches"], rotation=20)
    ax.set_ylabel("Объём кредитования (млн руб.)")
    ax.set_title("Распределение кредитного портфеля по филиалам (Вариант 13)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "portfolio_comparison.png", dpi=150)

    # Вывод ключевых результатов в консоль
    print("=== БАЗОВЫЙ СЦЕНАРИЙ ===")
    print(df_sol.to_string(index=False))
    print(f"\nДоход Z = {res_base['obj']:.4f} млн руб. | Проверка NumPy: {ver_base['is_feasible']}")
    print("Теневые цены:", res_base["shadow_prices"])
    print(f"\n=== ДЕФИЦИТНЫЙ СЦЕНАРИЙ (-20% B) ===")
    print(f"Доход Z = {res_def['obj']:.4f} млн руб. | Факт dZ = {actual_delta_Z:.4f} | Прогноз по теневой цене = {predicted_delta_Z:.4f}")
    print(f"\n=== СТРЕССОВЫЙ СЦЕНАРИЙ ===")
    print(f"Статус: {res_stress['message']}")
    if ef_res:
        print("Эластичный фильтр (минимальное ослабление для восстановления допустимости):")
        print(ef_res["relaxations"])


if __name__ == "__main__":
    main()