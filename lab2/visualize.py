from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


def plot_network(data: dict, x: np.ndarray, I: np.ndarray, save_path: Path):
    W, M, T = data["warehouses"], data["stores"], data["periods"]
    U = np.array(data["U"], dtype=float)
    V = np.array(data["V"], dtype=float)
    nW, nM, nT = len(W), len(M), len(T)

    G = nx.DiGraph()
    pos = {}
    node_colors = []

    for t in range(nT):
        x_w = t * 3.0
        x_m = t * 3.0 + 1.4
        for i in range(nW):
            node = f"W{i+1}_t{t+1}"
            G.add_node(node)
            pos[node] = (x_w, (nW - 1 - i) * 1.6 + 0.6)
            node_colors.append("#4C78A8")
        for j in range(nM):
            node = f"M{j+1}_t{t+1}"
            G.add_node(node)
            pos[node] = (x_m, (nM - 1 - j) * 1.2)
            node_colors.append("#72B7B2")

    edge_labels = {}
    edge_colors = []
    edge_widths = []

    for t in range(nT):
        # Транспортные дуги
        for i in range(nW):
            for j in range(nM):
                flow = x[t, i, j]
                if flow > 0.1:
                    u, v = f"W{i+1}_t{t+1}", f"M{j+1}_t{t+1}"
                    G.add_edge(u, v)
                    sat = abs(flow - U[i, j]) < 1e-5
                    edge_colors.append("#E45756" if sat else "#555555")
                    edge_widths.append(2.4 if sat else 1.2)
                    edge_labels[(u, v)] = f"{flow:.0f}/{U[i,j]:.0f}"
        # Дуги хранения
        if t + 1 < nT:
            for i in range(nW):
                stock = I[t, i]
                if stock > 0.1:
                    u, v = f"W{i+1}_t{t+1}", f"W{i+1}_t{t+2}"
                    G.add_edge(u, v)
                    sat = abs(stock - V[i]) < 1e-5
                    edge_colors.append("#E45756" if sat else "#F58518")
                    edge_widths.append(2.4 if sat else 1.6)
                    edge_labels[(u, v)] = f"I={stock:.0f}"

    fig, ax = plt.subplots(figsize=(16, 7))
    nx.draw_networkx_nodes(G, pos, node_size=750, node_color=node_colors, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7.5, font_color="white", font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths, arrows=True, arrowsize=12, ax=ax)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6.5, label_pos=0.35, ax=ax)

    ax.set_title("Пространственно-временная сеть перевозок (красный — насыщенные дуги, оранжевый — хранение)", fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)