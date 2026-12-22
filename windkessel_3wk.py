import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# --- parameters ---
T  = 0.8     # length of one heartbeat (s)
Ts = 0.3     # time the heart spends pushing (s)
SV = 70.0    # stroke volume: blood pumped per beat (mL)
Q0 = SV * np.pi / (2 * Ts)  # GAP 1: peak flow, your formula from Exercise 6

# --- the heart's inflow ---
def q_in(t):
    tn = t % T            # time since the current beat started
    if tn < Ts:
        return Q0 * np.sin(np.pi * tn / Ts)        # GAP 2: the sine hump while the heart pushes
    else:
        return 0.0        # GAP 3: flow while the heart relaxes

# --- plot it over 3 beats ---
times = np.linspace(0, 3*T, 1000)        # 1000 time points from 0 to 3 beats
flows = [q_in(t) for t in times]         # the inflow at each of those times

plt.plot(times, flows)
plt.xlabel("t (s)"); plt.ylabel("Q_in (mL/s)")
plt.savefig("figures/inflow.png", dpi=150)
plt.show()

# --- the Windkessel model ---
R = 1.0      # resistance (mmHg·s/mL)
C = 1.5      # compliance (mL/mmHg)
Zc = 0.05    # nozzle resistance (mmHg·s/mL)

def rhs(t, y):
    P = y[0]                 # current pressure
    dPdt = (q_in(t) - P/R)/C              # GAP 4: your Windkessel equation, solved for dP/dt
    return [dPdt]

sol = solve_ivp(rhs, t_span=(0, 10*T), y0=[80.0], max_step=0.001)

Q_at_times = np.array([q_in(t) for t in sol.t])   # inflow at every time the solver used
P_ao = sol.y[0]+Zc*Q_at_times                                       # GAP: the nozzle equation

plt.figure()                 # start a new, separate plot
plt.plot(sol.t, sol.y[0])
# --- check: exact decay on the last relaxation ---
t0 = 9*T + Ts                              # moment the heart stops pushing (7.5 s)
P0 = np.interp(t0, sol.t, sol.y[0])        # the simulated pressure at that moment
tt = np.linspace(t0, 10*T, 200)            # times from 7.5 s to 8.0 s
P_exact = P0 * np.exp(-(tt - t0) / (R*C))                              # GAP 5: your formula P0·e^(−(t − t0)/τ)
plt.plot(tt, P_exact, "--", label="exact decay")
plt.legend()
plt.xlabel("t (s)"); plt.ylabel("P (mmHg)")
plt.savefig("figures/pressure.png", dpi=150)
plt.show()

plt.figure()
plt.plot(sol.t, sol.y[0], label="2-element (balloon pressure P_C)")
plt.plot(sol.t, P_ao, label="3-element (aortic pressure P_ao)")
plt.xlabel("t (s)"); plt.ylabel("P (mmHg)"); plt.legend()
plt.savefig("figures/3wk_vs_2wk.png", dpi=150)
plt.show()