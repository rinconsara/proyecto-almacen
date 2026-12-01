"""Genera las figuras del informe a partir de results/ (ejecutar tras analisis.py).

    python src/figuras.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RES, FIG = RAIZ / "results", RAIZ / "figures"
FIG.mkdir(exist_ok=True)

AZUL, NARANJA, VERDE, GRIS = "#2478DD", "#F37433", "#00B894", "#555555"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "legend.frameon": False})
R = json.load(open(RES / "resultados.json", encoding="utf-8"))
C = np.array(R["sistema"]["c"])
REC = ["Banda\nde inducción", "Estación\nde clasificación", "Robot\nde carga"]


def guardar(fig, nombre):
    fig.savefig(FIG / f"{nombre}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{nombre}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_utilizacion():
    base = 100 * np.array(R["factibilidad_base"]["utilizacion"])
    alta = 100 * np.array(R["temporada_alta"]["utilizacion"])
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    b1 = ax.bar(x - w / 2, base, w, color=AZUL, label=r"Operación base ($A\mathbf{x}^\star$)")
    b2 = ax.bar(x + w / 2, alta, w, color=NARANJA, label=r"Temporada alta ($A\mathbf{d}$)")
    ax.axhline(100, color="k", lw=1.2); ax.axhline(85, color=GRIS, lw=1, ls="--")
    ax.text(2.62, 100.8, "capacidad", fontsize=8, ha="right")
    ax.text(2.62, 86, "meta 85 %", fontsize=8, ha="right", color=GRIS)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}",
                ha="center", fontsize=8)
    ax.set_xticks(x, REC); ax.set_ylim(0, 118); ax.set_xlim(-0.6, 2.7)
    ax.set_ylabel("Utilización (% de la capacidad)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    guardar(fig, "fig_utilizacion")


def fig_cargas():
    base = np.load(RES / "carga_simulada.npy"); alta = np.load(RES / "carga_simulada_alta.npy")
    b = np.array(R["sistema"]["b"]); p = R["montecarlo_extra"]["alta_cv03"]["prob_supera_capacidad"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    bins = np.linspace(38, 68, 60)
    for i, ax in enumerate(axs):
        ax.hist(base[:, i], bins, color=AZUL, alpha=0.85)
        ax.hist(alta[:, i], bins, color=NARANJA, alpha=0.75)
        ax.axvline(b[i], color=GRIS, ls="--", lw=1); ax.axvline(C[i], color="k", lw=1.4)
        ax.set_title(REC[i].replace("\n", " "), fontsize=9)
        ax.set_xlabel("min de uso por hora")
        ax.text(0.03, 0.96, f"Temporada alta:\n$P$(carga $>c_{i+1}$) = {100*p[i]:.1f} %",
                transform=ax.transAxes, fontsize=7, va="top")
    axs[0].set_ylabel("Horas simuladas")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=AZUL, label="Base"), Patch(color=NARANJA, label="Temporada alta"),
                        Line2D([], [], color=GRIS, ls="--", label=r"Meta $b_i$"),
                        Line2D([], [], color="k", label=r"Capacidad $c_i$")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    guardar(fig, "fig_cargas")


def fig_sensibilidad():
    x0 = np.array(R["solucion"]["x_gauss_jordan"])
    cols = {2: AZUL, 5: NARANJA, 10: VERDE}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, (d, col) in enumerate(cols.items()):
        X = np.load(RES / f"x_perturbadas_{d:02d}.npy")
        pos = np.arange(3) + (k - 1) * 0.25
        bp = ax.boxplot(X, positions=pos, widths=0.2, whis=(5, 95), showfliers=False,
                        patch_artist=True, medianprops=dict(color="white", lw=1.4))
        for patch in bp["boxes"]:
            patch.set(facecolor=col, edgecolor=col)
        for el in ("whiskers", "caps"):
            for ln in bp[el]:
                ln.set(color=col)
        ax.plot([], [], "s", color=col, label=fr"$\pm${d} %")
    ax.plot(np.arange(3), x0, "D", color="k", ms=5, label=r"$\mathbf{x}^\star$ (sin error)")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(3), ["Ruta 1\n(pequeños)", "Ruta 2\n(medianos)", "Ruta 3\n(grandes)"])
    ax.set_ylabel("Paquetes por hora")
    ax.legend(title=r"Error en $a_{ij}$", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    guardar(fig, "fig_sensibilidad")


def fig_valores_singulares():
    s3 = np.array(R["sistema"]["valores_singulares"]); s4 = np.array(R["sobredeterminado"]["valores_singulares"])
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for dx, s, col, lab in ((-w / 2, s3, AZUL, r"$A$ ($3\times3$)"), (w / 2, s4, NARANJA, r"$A_4$ ($4\times3$)")):
        bars = ax.bar(x + dx, s, w, color=col, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{b.get_height():.4f}",
                    ha="center", fontsize=7)
    ax.set_xticks(x, [r"$\sigma_1$", r"$\sigma_2$", r"$\sigma_3$"]); ax.set_ylabel("Valor singular")
    ax.set_ylim(0, 0.29); ax.legend()
    guardar(fig, "fig_valores_singulares")


if __name__ == "__main__":
    fig_utilizacion(); fig_cargas(); fig_sensibilidad(); fig_valores_singulares()
    print("Figuras en", FIG)
