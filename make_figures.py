"""Make the final, consistently styled figures for the write-up and LinkedIn.

Saves each figure twice into figures/paper/: PDF (for LaTeX) and PNG (for LinkedIn).
All results come from the same model files used in the experiments.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.integrate import solve_ivp

import experiments                       # run(C, R, Emax) -> last-beat results
from heart import T

# ---------- shared style ----------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"healthy": "#257de0", "stiff": "#f47230", "narrow": "#00b894", "weak": "#f2a600"}
LABEL = {"healthy": "Healthy", "stiff": "Stiff arteries (C halved)",
         "narrow": "Narrow vessels (R doubled)", "weak": "Weak heart (E$_{max}$ halved)"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.labelcolor": INK2, "axes.edgecolor": "#bbbbbb",
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 100, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})


def save(fig, name):
    fig.savefig(f"figures/paper/{name}.pdf")
    fig.savefig(f"figures/paper/{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


# ---------- Figure 1: the model as a circuit ----------
def fig_model():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
    boxes = [(0.1, "Filling side\n$P_{fill}$ = 8 mmHg", "#f3f3f3"),
             (2.35, "Ventricle (pump)\n$P_{lv}=E(t)\\,(V_{lv}-V_0)$", "#dbe9fa"),
             (5.05, "Nozzle\n$Z_c$", "#f3f3f3"),
             (6.55, "Big arteries\n(balloon, $C$)", "#dbe9fa"),
             (8.65, "Small vessels\n(hole, $R$)", "#f3f3f3")]
    widths = [1.7, 2.1, 1.0, 1.6, 1.3]
    for (x, text, fc), w in zip(boxes, widths):
        ax.add_patch(FancyBboxPatch((x, 0.9), w, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec="#9aa7b5", lw=1.2))
        ax.text(x + w / 2, 1.4, text, ha="center", va="center", fontsize=9.5, color=INK)
    arrows = [(1.8, 2.35, "mitral\nvalve"), (4.45, 5.05, "aortic\nvalve"), (6.05, 6.55, ""), (8.15, 8.65, "")]
    for x0, x1, lab in arrows:
        ax.add_patch(FancyArrowPatch((x0, 1.4), (x1, 1.4), arrowstyle="-|>", mutation_scale=14,
                                     color=INK2, lw=1.5))
        if lab:
            ax.text((x0 + x1) / 2, 0.55, lab, ha="center", va="center", fontsize=8.5, color=INK2)
    ax.text(5, 2.35, "Blood flow  →", ha="center", fontsize=10, color=INK2)
    save(fig, "fig1_model")


# ---------- one panel per figure ----------
SIZE = (6.4, 3.8)


def panel():
    return plt.subplots(figsize=SIZE)


# ---------- Figure 2: validation of the Windkessel against exact results ----------
def fig_validation():
    Ts, SV, R, C, Zc = 0.3, 70.0, 1.0, 1.5, 0.05
    Q0 = SV * np.pi / (2 * Ts)
    q = lambda t: Q0 * np.sin(np.pi * (t % T) / Ts) if (t % T) < Ts else 0.0
    sol = solve_ivp(lambda t, y: [(q(t) - y[0] / R) / C], (0, 10 * T), [80.0], max_step=0.001)
    t, P = sol.t, sol.y[0]
    t0 = 9 * T + Ts
    P0 = np.interp(t0, t, P)
    tt = np.linspace(t0, 10 * T, 200)
    P_ao = P + Zc * np.array([q(ti) for ti in t])

    fig, ax = panel()
    w = t > 8 * T
    ax.plot(t[w], P[w], color=COL["healthy"], label="simulation")
    ax.plot(tt, P0 * np.exp(-(tt - t0) / (R * C)), "--", color=INK, lw=2,
            label=r"exact decay $P_0e^{-(t-t_0)/RC}$")
    ax.set_title("2-element model: simulation vs exact")
    ax.set_xlabel("time (s)"); ax.set_ylabel("pressure (mmHg)")
    ax.set_ylim(70, 116); ax.legend(loc="upper center", ncol=2, fontsize=9)
    save(fig, "fig2_exact_decay")

    fig, ax = panel()
    m = t > 8 * T
    ax.plot(t[m] - 8 * T, P[m], color=COL["healthy"], label="2-element ($P_C$)")
    ax.plot(t[m] - 8 * T, P_ao[m], color=COL["stiff"], label="3-element ($P_{ao}$)")
    ax.set_title("Adding the nozzle raises only the peak")
    ax.set_xlabel("time (s)"); ax.set_ylabel("pressure (mmHg)"); ax.legend(loc="upper right")
    save(fig, "fig3_nozzle")


# ---------- run the four cases once ----------
CASES = {"healthy": experiments.run(),
         "stiff":   experiments.run(C=0.75),
         "narrow":  experiments.run(R=2.0),
         "weak":    experiments.run(Emax=1.0)}


# ---------- the healthy heart ----------
def fig_baseline():
    r = CASES["healthy"]
    fig, ax = panel()
    ax.plot(r["t"], r["P_lv"], color=COL["healthy"], label="ventricle $P_{lv}$")
    ax.plot(r["t"], r["P_ao"], color=INK, lw=1.6, label="aorta $P_{ao}$")
    ax.set_title(f"One heartbeat: {r['top']:.0f}/{r['bottom']:.0f} mmHg, {r['CO']:.1f} L/min")
    ax.set_xlabel("time in beat (s)"); ax.set_ylabel("pressure (mmHg)"); ax.legend()
    save(fig, "fig4_heartbeat")

    fig, ax = panel()
    ax.plot(r["V_lv"], r["P_lv"], color=COL["healthy"])
    ax.set_title("Pressure–volume loop")
    ax.set_xlabel("ventricle volume (mL)"); ax.set_ylabel("ventricle pressure (mmHg)")
    V, P = r["V_lv"], r["P_lv"]
    ax.set_ylim(0, P.max() + 18)
    ax.annotate("filling", (0.5 * (V.min() + V.max()), 10), ha="center", va="bottom", color=INK2)
    ax.annotate("ejection", (0.5 * (V.min() + V.max()), P.max() + 3), ha="center", va="bottom", color=INK2)
    ax.annotate("contraction", (V.max() - 1, 0.45 * P.max()), ha="right", color=INK2, rotation=90, va="center")
    ax.annotate("relaxation", (V.min() + 1, 0.45 * P.max()), ha="left", color=INK2, rotation=90, va="center")
    ax.annotate(f"stroke volume {r['SV']:.0f} mL", xy=(0.5, 0.5), xycoords="axes fraction",
                ha="center", color=INK, fontsize=11)
    save(fig, "fig5_pv_loop")


# ---------- the three experiments ----------
def fig_experiments():
    fig, ax = panel()
    for k, r in CASES.items():
        ax.plot(r["t"], r["P_ao"], color=COL[k], label=LABEL[k], lw=2.4 if k == "healthy" else 2)
    ax.set_title("Blood pressure over one beat")
    ax.set_xlabel("time in beat (s)"); ax.set_ylabel("aortic pressure (mmHg)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
    save(fig, "fig6_pressure_cases")

    fig, ax = panel()
    for k, r in CASES.items():
        ax.plot(r["V_lv"], r["P_lv"], color=COL[k], label=LABEL[k], lw=2.4 if k == "healthy" else 2)
    ax.set_title("Pressure–volume loops")
    ax.set_xlabel("ventricle volume (mL)"); ax.set_ylabel("ventricle pressure (mmHg)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
    save(fig, "fig7_pv_loops_cases")


# ---------- summary of the numbers ----------
def fig_summary():
    keys = list(CASES)
    x = np.arange(len(keys))
    short = ["Healthy", "Stiff\narteries", "Narrow\nvessels", "Weak\nheart"]

    fig, ax = panel()
    for i, k in enumerate(keys):
        r = CASES[k]
        ax.plot([i, i], [r["bottom"], r["top"]], color=COL[k], lw=10, solid_capstyle="round")
        ax.text(i + 0.18, r["top"], f"{r['top']:.0f}", va="center", color=INK, fontsize=9)
        ax.text(i + 0.18, r["bottom"], f"{r['bottom']:.0f}", va="center", color=INK, fontsize=9)
    ax.set_xticks(x, short); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(keys) - 0.3)
    ax.set_title("Blood pressure range (systolic / diastolic)")
    ax.set_ylabel("aortic pressure (mmHg)")
    save(fig, "fig8_bp_range")

    fig, ax = panel()
    for i, k in enumerate(keys):
        r = CASES[k]
        ax.bar(i, r["CO"], color=COL[k], width=0.6)
        ax.text(i, r["CO"] + 0.08, f"{r['CO']:.1f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, short); ax.grid(axis="x", visible=False)
    ax.set_title("Cardiac output")
    ax.set_ylabel("L/min"); ax.set_ylim(0, 6.5)
    save(fig, "fig9_cardiac_output")


if __name__ == "__main__":
    fig_model(); fig_validation(); fig_baseline(); fig_experiments(); fig_summary()
