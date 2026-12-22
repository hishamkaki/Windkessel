"""Experiments: turn one knob at a time and compare with the healthy baseline.

Experiment 1: stiff arteries (lower C, the arteries' stretchiness).
Experiment 2: narrow small vessels / hypertension (higher R).
Experiment 3: weak heart / heart failure (lower Emax).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

import heart
import heart_wk                          # the pumping heart + valves + 3-element Windkessel
from heart import T


def run(C=1.5, R=1.0, Emax=2.0, n_beats=15):
    """Simulate with the chosen C, R and Emax; return the last beat's results."""
    heart_wk.C = C                       # set the knobs used inside heart_wk's equations
    heart_wk.R = R
    heart.Emax = Emax                    # how hard the heart can squeeze (used by E(t))
    sol = solve_ivp(heart_wk.rhs, (0, n_beats * T), y0=[120.0, 80.0], max_step=0.0005)
    t, V_lv, P_C = sol.t, sol.y[0], sol.y[1]
    out = np.array([heart_wk.flows(ti, Vi, Pi) for ti, Vi, Pi in zip(t, V_lv, P_C)])
    P_lv, Q_av = out[:, 0], out[:, 2]
    P_ao = P_C + heart_wk.Zc * Q_av       # pressure at the aorta entrance
    last = t > (n_beats - 1) * T          # keep only the last (settled) beat
    t_last = t[last] - t[last][0]         # restart the clock at 0 for plotting
    mean = np.trapezoid(P_ao[last], t[last]) / (t[last][-1] - t[last][0])
    SV = V_lv[last].max() - V_lv[last].min()
    return dict(t=t_last, P_ao=P_ao[last], P_lv=P_lv[last], V_lv=V_lv[last],
                top=P_ao[last].max(), bottom=P_ao[last].min(), mean=mean,
                SV=SV, CO=SV / T * 60 / 1000)


if __name__ == "__main__":
    healthy = run(C=1.5, R=1.0)
    stiff   = run(C=0.75, R=1.0)          # Experiment 1: stiff arteries
    narrow  = run(C=1.5, R=2.0)           # Experiment 2: narrow small vessels (hypertension)
    weak    = run(Emax=1.0)               # Experiment 3: weak heart (heart failure)

    cases = [("healthy", healthy), ("stiff C=0.75", stiff), ("narrow R=2.0", narrow), ("weak Emax=1.0", weak)]
    print(f"{'':16}{'top':>6}{'bottom':>8}{'mean':>7}{'pulse':>7}{'SV (mL)':>9}{'CO (L/min)':>11}")
    for name, r in cases:
        print(f"{name:16}{r['top']:6.0f}{r['bottom']:8.0f}{r['mean']:7.1f}"
              f"{r['top'] - r['bottom']:7.0f}{r['SV']:9.0f}{r['CO']:11.2f}")

    for fname, pair in [("exp1_stiff_arteries", [cases[0], cases[1]]),
                        ("exp2_narrow_vessels", [cases[0], cases[2]]),
                        ("exp3_weak_heart",     [cases[0], cases[3]])]:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, r in pair:
            ax[0].plot(r["t"], r["P_ao"], label=name)
            ax[1].plot(r["V_lv"], r["P_lv"], label=name)
        ax[0].set_xlabel("time in beat (s)"); ax[0].set_ylabel("aortic pressure (mmHg)")
        ax[0].set_title("Blood pressure over one beat"); ax[0].legend()
        ax[1].set_xlabel("ventricle volume (mL)"); ax[1].set_ylabel("ventricle pressure (mmHg)")
        ax[1].set_title("PV loop"); ax[1].legend()
        plt.tight_layout()
        plt.savefig(f"figures/{fname}.png", dpi=150)
    plt.show()
