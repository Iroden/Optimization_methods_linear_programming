import copy
from pathlib import Path
import numpy as np
import pandas as pd

from data_gen import generate_and_save_data, load_data
from model import solve_primal
from dual_model import solve_dual
from verifier import verify_network_solution
from heuristic import run_greedy_heuristic
from visualize import plot_network

DATA_PATH = Path("data/variant13_lab2_data.json")
OUT_DIR = Path("outputs")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_and_save_data(DATA_PATH)
    base_data = load_data(DATA_PATH)

    W, M, T = base_data["warehouses"], base_data["stores"], base_data["periods"]
    U = np.array(base_data["U"], dtype=float)
    V = np.array(base_data["V"], dtype=float)

    # 1. Базовый сценарий
    res_base = solve_primal(base_data)
    ver_base = verify_network_solution(base_data, res_base["x"], res_base["I"], res_base["obj"])
    (OUT_DIR / "solver_base.log").write_text(res_base["log"], encoding="utf-8")

    # Сохраняем таблицу потоков (CSV)
    rows = []
    for t_idx, t in enumerate(T):
        for i, w in enumerate(W):
            for j, m in enumerate(M):
                if res_base["x"][t_idx, i, j] > 1e-6:
                    rows.append({
                        "Период": t, "Откуда": w, "Куда": m, "Тип": "Перевозка",
                        "Поток_т": round(float(res_base["x"][t_idx, i, j]), 4),
                        "Лимит_т": float(U[i, j]),
                        "Насыщена": abs(res_base["x"][t_idx, i, j] - U[i, j]) < 1e-5,
                    })
            if res_base["I"][t_idx, i] > 1e-6:
                rows.append({
                    "Период": t, "Откуда": w, "Куда": f"{w} (t+1)", "Тип": "Хранение",
                    "Поток_т": round(float(res_base["I"][t_idx, i]), 4),
                    "Лимит_т": float(V[i]),
                    "Насыщена": abs(res_base["I"][t_idx, i] - V[i]) < 1e-5,
                })
    pd.DataFrame(rows).to_csv(OUT_DIR / "solution_base.csv", index=False)

    # Визуализация сети
    plot_network(base_data, res_base["x"], res_base["I"], OUT_DIR / "network_flows.png")

    # 2. Задание со звёздочкой: двойственная модель
    res_dual = solve_dual(base_data)
    duality_gap = abs(res_base["obj"] - res_dual["dual_obj"])

    # 3. Сценарий «Отказ самой загруженной дуги»
    total_ij = res_base["x"].sum(axis=0)
    bi, bj = np.unravel_index(np.argmax(total_ij), total_ij.shape)
    fail_data = copy.deepcopy(base_data)
    fail_data["U"][bi][bj] = 0.0
    res_fail = solve_primal(fail_data)
    ver_fail = verify_network_solution(fail_data, res_fail["x"], res_fail["I"], res_fail["obj"])
    (OUT_DIR / "solver_fail.log").write_text(res_fail["log"], encoding="utf-8")

    # 4. Сценарий «Рост спроса на 20%»
    dem_data = copy.deepcopy(base_data)
    dem_data["D"] = (np.array(base_data["D"]) * 1.20).round(2).tolist()
    res_dem = solve_primal(dem_data)
    (OUT_DIR / "solver_demand20.log").write_text(res_dem["log"], encoding="utf-8")

    # 5. Жадная эвристика
    greedy = run_greedy_heuristic(base_data)

    # Сводка сценариев (CSV)
    df_scen = pd.DataFrame([
        {"Сценарий": "Базовый (LP)", "Статус": res_base["message"], "Затраты_тыс_руб": round(res_base["obj"], 2), "Проверка_NumPy": ver_base["is_feasible"]},
        {"Сценарий": f"Отказ дуги ({W[bi]}->{M[bj]})", "Статус": res_fail["message"], "Затраты_тыс_руб": round(res_fail["obj"], 2), "Проверка_NumPy": ver_fail["is_feasible"]},
        {"Сценарий": "Рост спроса (+20%)", "Статус": res_dem["message"], "Затраты_тыс_руб": None, "Проверка_NumPy": False},
        {"Сценарий": "Жадная эвристика", "Статус": "Feasible" if greedy["feasible"] else "Infeasible (нарушения)", "Затраты_тыс_руб": round(greedy["cost"], 2), "Проверка_NumPy": greedy["feasible"]},
    ])
    df_scen.to_csv(OUT_DIR / "scenarios.csv", index=False)

    print("=== БАЗОВЫЙ СЦЕНАРИЙ ===")
    print(f"Затраты Z = {res_base['obj']:.2f} тыс. руб. | Проверка NumPy: {ver_base['is_feasible']} | Итерации: {res_base['nit']}")
    print(f"Двойственная задача (*): W = {res_dual['dual_obj']:.2f} тыс. руб. | Зазор |Z - W| = {duality_gap:.2e}")
    print(f"\n=== ОТКАЗ САМОЙ ЗАГРУЖЕННОЙ ДУГИ ({W[bi]} -> {M[bj]}) ===")
    print(f"Затраты Z = {res_fail['obj']:.2f} тыс. руб. | Ущерб dZ = +{res_fail['obj'] - res_base['obj']:.2f} тыс. руб.")
    print(f"\n=== РОСТ СПРОСА (+20%) ===")
    print(f"Статус: {res_dem['message']}")
    print(f"\n=== ЖАДНАЯ ЭВРИСТИКА ===")
    print(f"Затраты = {greedy['cost']:.2f} тыс. руб. | Допустима: {greedy['feasible']} | Неудовлетворённый спрос: {greedy['unmet_demand']:.2f} т | Переполнение складов: {greedy['storage_overflow']:.2f} т")


if __name__ == "__main__":
    main()