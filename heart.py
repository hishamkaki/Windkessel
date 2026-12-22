"""Heart model, part 1: the ventricle's stiffness E(t) over a heartbeat.

The left ventricle is modelled as a bag whose stiffness (elastance) rises and
falls every beat (Suga & Sagawa time-varying elastance):

    P_lv = E(t) * (V_lv - V0)

This file builds E(t) and plots it. Valves and blood flow come next.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- parameters ---
T    = 0.8     # one heartbeat (s), i.e. 75 beats per minute
Ts   = 0.3     # time for the muscle to reach full squeeze (s)
Tr   = 0.15    # time for the muscle to relax again (s)
Emax = 2.0     # stiffness at full squeeze (mmHg/mL)
Emin = 0.06    # stiffness when fully relaxed (mmHg/mL)
V0   = 10.0    # volume at which the ventricle has zero pressure (mL)


def activation(t):
    """How 'switched on' the heart muscle is: 0 = fully relaxed, 1 = fully squeezed."""
    tn = t % T                                    # time since this beat started
    if tn < Ts:                                   # squeezing: smooth rise 0 -> 1
        return 0.5 * (1 - np.cos(np.pi * tn / Ts))
    elif tn < Ts + Tr:                            # relaxing: smooth fall 1 -> 0
        return 0.5 * (1 + np.cos(np.pi * (tn - Ts) / Tr))
    else:                                         # resting until the next beat
        return 0.0


def E(t):
    """Elastance (stiffness) of the ventricle at time t, in mmHg/mL."""
    return Emin + (Emax - Emin) * activation(t)


if __name__ == "__main__":
    times = np.linspace(0, 3 * T, 1000)
    plt.plot(times, [E(t) for t in times])
    plt.axhline(2/3,  ls="--", color="grey", label="aortic valve opens (E = 2/3, if V = 130 mL)")
    plt.axhline(4/25, ls=":",  color="grey", label="mitral valve opens (E = 4/25, if V = 60 mL)")
    plt.xlabel("t (s)"); plt.ylabel("E (mmHg/mL)")
    plt.title("Ventricle stiffness over three heartbeats")
    plt.legend()
    plt.savefig("figures/elastance.png", dpi=150)
    plt.show()
