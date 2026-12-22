import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def rhs(t,y):
    return -2*y #the ODE dy/dt = -y

sol = solve_ivp(rhs, t_span=(0, 5), y0=[3.0], max_step=0.01)

plt.plot(sol.t, sol.y[0], label="numerical")
plt.plot(sol.t, 3*np.exp(-2*sol.t), "--", label="exact")
plt.xlabel("t"); plt.ylabel("y"); plt.legend()
plt.show()