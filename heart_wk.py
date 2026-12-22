"""Heart model, part 2: a pumping ventricle with valves, connected to the
3-element Windkessel.

Blood path:  filling side (fixed 8 mmHg) --mitral valve--> ventricle
             --aortic valve + nozzle Zc--> arteries (balloon C) --hole R--> out

Unknowns the computer tracks over time (the "state"):
    V_lv : blood volume in the ventricle (mL)
    P_C  : pressure inside the arterial balloon (mmHg)

Valves are one-way: flow = (pressure difference) / (valve resistance) when the
difference pushes forwards, and 0 otherwise.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from heart import T, E, V0           # the ventricle stiffness from heart.py

# --- parameters ---
P_fill = 8.0      # pressure on the filling side (mmHg), kept fixed for now
R_mv   = 0.005    # mitral valve resistance (mmHg·s/mL)
R_av   = 0.001    # aortic valve resistance (mmHg·s/mL)
Zc     = 0.05     # nozzle resistance at the aorta entrance (mmHg·s/mL)
R      = 1.0      # resistance of the small vessels (mmHg·s/mL)
C      = 1.5      # compliance (stretchiness) of the big arteries (mL/mmHg)


def flows(t, V_lv, P_C):
    """Pressures and valve flows at time t."""
    P_lv = E(t) * (V_lv - V0)                       # ventricle pressure
    Q_mv = max(P_fill - P_lv, 0.0) / R_mv           # in through the mitral valve
    Q_av = max(P_lv - P_C, 0.0) / (R_av + Zc)       # out through aortic valve + nozzle
    return P_lv, Q_mv, Q_av


def rhs(t, y):
    V_lv, P_C = y
    P_lv, Q_mv, Q_av = flows(t, V_lv, P_C)
    dV_dt  = Q_mv - Q_av                 # ventricle: in minus out
    dPC_dt = (Q_av - P_C / R) / C        # arteries: your Lesson 1 equation
    return [dV_dt, dPC_dt]


if __name__ == "__main__":
    n_beats = 15
    sol = solve_ivp(rhs, (0, n_beats * T), y0=[120.0, 80.0], max_step=0.0005)

    t, V_lv, P_C = sol.t, sol.y[0], sol.y[1]
    out = np.array([flows(ti, Vi, Pi) for ti, Vi, Pi in zip(t, V_lv, P_C)])
    P_lv, Q_av = out[:, 0], out[:, 2]
    P_ao = P_C + Zc * Q_av                 # pressure at the aorta entrance

    last = t > (n_beats - 1) * T           # look at the last beat only
    SV = V_lv[last].max() - V_lv[last].min()
    print(f"Blood pressure (aortic): {P_ao[last].max():.0f}/{P_ao[last].min():.0f} mmHg")
    print(f"Stroke volume: {SV:.0f} mL   Cardiac output: {SV / T * 60 / 1000:.1f} L/min")
    print(f"Ventricle volume: {V_lv[last].max():.0f} mL (full) to {V_lv[last].min():.0f} mL (empty)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t[last], P_lv[last], label="ventricle P_lv")
    ax[0].plot(t[last], P_ao[last], label="aorta P_ao")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("P (mmHg)"); ax[0].legend()
    ax[0].set_title("Pressures over one heartbeat")
    ax[1].plot(V_lv[last], P_lv[last])
    ax[1].set_xlabel("ventricle volume (mL)"); ax[1].set_ylabel("ventricle pressure (mmHg)")
    ax[1].set_title("PV loop")
    plt.tight_layout()
    plt.savefig("figures/heart_wk.png", dpi=150)
    plt.show()
