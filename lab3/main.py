from pathlib import Path
import numpy as np
import pandas as pd

from data_gen import generate_instance, save_data, load_data, SEED
from model import solve_supplier_milp
from verifier import verify_milp_solution
from heuristic import run_greedy_heuristic
from experiments import run_scenarios, run_scaling_experiment, run_big_m_experiment

DATA_PATH = Path("data/variant13_lab3_data.json")
OUT_DIR = Path("outputs")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_data(generate_instance(5, 4, SEED), DATA_PATH)
    base_data = load_data(DATA_PATH)

    # 1. MILP и LP-релаксация
    res_lp = solve_supplier_milp(base_data, relax=True)
    res_milp = solve_supplier_milp(base_data, relax=False)
    ver_milp = verify_milp_solution(base_data, res_milp["x1"], res_milp["x2"], res_milp["y"], res_milp["obj"])

    (OUT_DIR / "solver_lp_relax.log").write_text(res_lp["log"], encoding="utf-8")
    (OUT_DIR / "solver_milp_base.log").write_text(res_milp["log"], encoding="utf-8")

    int_gap = (res_milp["obj"] - res_lp["obj"]) / res_milp["obj"] * 100.0

    # Таблица оптимального плана закупок (CSV)
    rows = []
    for i, s_name in enumerate(base_data["suppliers"]):
        for j, g_name in enumerate(base_data["goods"]):
            qty = res_milp["x1"][i, j] + res_milp["x2"][i, j]
            if qty > 1e-6:
                rows.append({
                    "Поставщик": s_name,
                    "Товар": g_name,
                    "Объём_т": round(float(qty), 2),
                    "Порог_скидки_Q": base_data["Q"][i][j],
                    "Скидка_активна_y": int(round(res_milp["y"][i, j])),
                    "Цена_тыс_руб": base_data["p2"][i][j] if round(res_milp["y"][i, j]) == 1 else base_data["p1"][i][j],
                })
    df_sol = pd.DataFrame(rows)
    df_sol.to_csv(OUT_DIR / "solution_base.csv", index=False)

    # 2. Сценарный анализ, масштабирование и тест big-M
    df_scen = run_scenarios(base_data)
    df_scen.to_csv(OUT_DIR / "scenarios.csv", index=False)

    df_scale = run_scaling_experiment(OUT_DIR / "scaling_curve.png")
    df_scale.to_csv(OUT_DIR / "scaling.csv", index=False)

    df_bigm = run_big_m_experiment(base_data)
    df_bigm.to_csv(OUT_DIR / "big_m.csv", index=False)

    # 3. Жадная эвристика
    greedy = run_greedy_heuristic(base_data)
    greedy_gap = (greedy["cost"] - res_milp["obj"]) / res_milp["obj"] * 100.0

    print("=== 1. LP-РЕЛАКСАЦИЯ VS MILP (БАЗОВЫЙ) ===")
    print(f"LP-релаксация: {res_lp['obj']:.4f} тыс. руб. | MILP: {res_milp['obj']:.4f} тыс. руб. | Интегральный зазор: {int_gap:.2f}%")
    print(f"Проверка NumPy: {ver_milp['is_feasible']} | Активных скидок (y=1): {int(np.sum(np.round(res_milp['y'])))}")
    print("\nДробные переменные y_ij в LP-релаксации:")
    print(np.round(res_lp["y"], 3))
    print("\nОптимальный план закупок:")
    print(df_sol.to_string(index=False))

    print("\n=== 2. СЦЕНАРИИ ===")
    print(df_scen.to_string(index=False))

    print("\n=== 3. МАСШТАБИРОВАНИЕ ===")
    print(df_scale.to_string(index=False))

    print("\n=== 4. ЭКСПЕРИМЕНТ BIG-M ===")
    print(df_bigm.to_string(index=False))

    print("\n=== 5. ЖАДНАЯ ЭВРИСТИКА ===")
    print(f"Затраты эвристики: {greedy['cost']:.2f} тыс. руб. | Допустима: {greedy['feasible']} | Зазор к MILP: +{greedy_gap:.2f}% | Время: {greedy['time_sec']*1000:.2f} мс")


if __name__ == "__main__":
    main()