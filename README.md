# How stiff arteries, narrow vessels and a weak heart change blood pressure

A simplified model of the left ventricle and the arteries it pumps into, written in Python.

**Paper:** [`paper/windkessel.pdf`](paper/windkessel.pdf) · Author: Hisham Kaki, BSc Mathematics, City St George's, University of London (2026)

![Pressure–volume loops for all four cases](figures/paper/fig7_pv_loops_cases.png)

## About

My model is a simplified representation of the left ventricle, pumping blood into the body's arteries and small vessels. I investigated how the left ventricle would provide different outputs, a PV loop and blood pressure, under different circumstances: stiff arteries, narrow vessels, and a weak heart. For each experiment I changed one thing: I halved the compliance of the big arteries, doubled the resistance of the small vessels, and halved the maximum elastance. In every case the cardiac output decreased, even when the heart itself was healthy. Narrow vessels did the most damage to blood pressure, drastically increasing it, a weak heart lowered it, and stiff arteries widened the pulse pressure.

## Results

| Case | Change | Blood pressure, systolic/diastolic (mmHg) | Mean (mmHg) | Stroke volume (mL) | Cardiac output (L/min) |
|---|---|---|---|---|---|
| Healthy | none | 127/75 | 98.6 | 75 | 5.64 |
| Stiff arteries | C halved (1.5 to 0.75) | 130/56 | 92.7 | 71 | 5.30 |
| Narrow vessels | R doubled (1.0 to 2.0) | 165/123 | 141.2 | 55 | 4.14 |
| Weak heart | E_max halved (2.0 to 1.0) | 87/52 | 67.3 | 51 | 3.85 |

![Systolic and diastolic pressure for each case](figures/paper/fig8_bp_range.png)

![Cardiac output for each case](figures/paper/fig9_cardiac_output.png)

## The model

![Structure of the model](figures/paper/fig1_model.png)

- **Ventricle:** time-varying elastance, P_lv = E(t)(V_lv − V0) (Suga et al. 1973)
- **Valves:** one-way resistors (mitral and aortic)
- **Arteries:** 3-element Windkessel (compliance C, small-vessel resistance R, characteristic impedance Z_c)
- Two ODEs, for the ventricle volume and the arterial pressure, solved with `scipy.integrate.solve_ivp` over 15 beats; results are from the last beat.
- Checked against two exact results: the diastolic decay P_0 e^(−t/RC), and the mean pressure (R + Z_c) × mean flow, which held in all four cases.

Full equations, parameters and discussion are in the paper.

## Files

| File | What it does |
|---|---|
| `toy_ode.py` | first `solve_ivp` test: dy/dt = −2y against its exact solution |
| `windkessel_2wk.py` | 2-element Windkessel with a prescribed inflow, checked against the exact decay |
| `windkessel_3wk.py` | 3-element Windkessel, compared with the 2-element model |
| `heart.py` | the ventricle's time-varying elastance E(t) |
| `heart_wk.py` | heart + valves + 3-element Windkessel (the full model) |
| `experiments.py` | runs the healthy case and the three experiments and prints the results table |
| `make_figures.py` | makes the nine paper figures in `figures/paper/` |
| `paper/` | the LaTeX source and the PDF |

## Run

```bash
pip3 install numpy scipy matplotlib
python3 experiments.py     # results table + experiment plots
python3 make_figures.py    # paper figures
```

## Limitations

One chamber of four; a fixed filling pressure instead of a closed loop; no nervous-system response (fixed heart rate); parameters from typical published ranges, not fitted to patients, and not compared with patient data. Next steps: an assist pump (LVAD) for the weak heart, and closing the loop.
