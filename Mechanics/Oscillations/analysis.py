import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress

# FIRST ASSIGNMENT - UNDAMPED OSCILLATIONS

# FINDING OMEGA

undamped_runs = pd.read_csv('data/undamped_natural_freq_py.csv', sep=';', decimal=',')
undamped_omegas = []
delta_ts = []
for r in range(1, 7):
    run = undamped_runs[[f't_{r}', f'theta1_{r}']].dropna()
    t = run[f't_{r}'].to_numpy()
    theta = run[f'theta1_{r}'].to_numpy()
    peaks, _ = find_peaks(theta, prominence=0.1)
    delta_t = np.diff(t[peaks])
    delta_ts.append(delta_t)
    mean_t = np.mean(delta_t)
    omega = 2 * np.pi / mean_t
    undamped_omegas.append(omega)

    # SHOWING LINEAR DAMPING
    if r == 8:
        plt.figure(figsize=(10, 5))
        plt.plot(run[f't_{r}'], run[f'theta1_{r}'], 'b-')
        plt.plot(t[peaks], theta[peaks], 'ro-')
        plt.grid(True)
        plt.show()

mean_w0 = np.mean(undamped_omegas)
print("Mean omega:", mean_w0)
sderror_w0 = np.std(undamped_omegas, ddof=1) / np.sqrt(6)
print("Standard deviation error in omega:", sderror_w0)

# SECOND ASSIGNMENT - DAMPED OSCILLATIONS

damped_runs = pd.read_csv('data/damped_natural_freq_py.csv', sep=';', decimal=',')
damped_gammas = []
for r in range(1, 7):
    run = damped_runs[[f't_{r}', f'theta1_{r}']].dropna()
    t = run[f't_{r}'].to_numpy()
    theta = run[f'theta1_{r}'].to_numpy()
    peaks, _ = find_peaks(theta, prominence=0.1)
    ln_theta_peaks = np.log(theta[peaks])
    res = linregress(t[peaks], ln_theta_peaks)
    gamma = -res.slope
    damped_gammas.append(gamma)
    fit_line = res.slope * t[peaks] + res.intercept

    # (SUPPOSEDLY) SHOWING EXPONENTIAL DAMPING - SEMILOG PLOT, SHOULD BE LINEAR
    if r == 8:
        plt.figure(figsize=(10, 5))
        plt.plot(t[peaks], ln_theta_peaks, 'bo')
        plt.plot(t[peaks], fit_line, 'r--')
        plt.grid(True)
        plt.show()

mean_gamma = np.mean(damped_gammas)
print("Mean gamma:", mean_gamma)
sderror_gamma = np.std(damped_gammas, ddof=1) / np.sqrt(6)
print("Standard deviation in gamma:", sderror_gamma)

# THIRD ASSIGNMENT - DRIVEN OSCILLATIONS

# PLOT ANY RUN

run_number = 40
driven_runs = pd.read_csv('data/driven_freq_combined_py.csv', sep=';', decimal=',')
sample_run = driven_runs[[f't_{run_number}', f'theta1_{run_number}', f'theta2_{run_number}']].dropna()

# plt.figure(figsize=(10, 5))
# plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta1_{run_number}'], 'r-', label='theta1')
# plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta2_{run_number}'], 'b-', label='theta2')
# plt.axvline(8, color='k', linestyle='--')
# plt.grid(True)
# plt.legend()
# plt.show()

# CALCULATING FINAL VALUES
omega_ds = []
amps = []
amp_sds = []
phases = []
for r in range(1, 52):
    run = driven_runs[[f't_{r}', f'theta1_{r}', f'theta2_{r}']].dropna()
    t = np.array(run[f't_{r}'])
    theta1 = np.array(run[f'theta1_{r}'])
    theta2 = np.array(run[f'theta2_{r}'])
    mask = t >= 10
    t_steady = t[mask]
    theta1_steady = theta1[mask]
    theta2_steady = theta2[mask]

    th2_peaks, _ = find_peaks(theta2_steady, prominence=0.3)
    omega_d = 2 * np.pi / np.mean(np.diff(t_steady[th2_peaks]))

    th1_peaks, _ = find_peaks(theta1_steady, prominence=0.3)
    th1_nadirs, _ = find_peaks(-theta1_steady, prominence=0.3)
    amp = (np.mean(theta1_steady[th1_peaks]) - np.mean(theta1_steady[th1_nadirs])) / 2
    n = min(len(th1_peaks), len(th1_nadirs))
    amp_sd = np.std((theta1_steady[th1_peaks[:n]] - theta1_steady[th1_nadirs[:n]]) / 2, ddof=1)
    amp_sds.append(amp_sd)

    X = np.column_stack([np.cos(omega_d * t_steady), np.sin(omega_d * t_steady), np.ones_like(t_steady)])
    c1 = np.linalg.lstsq(X, theta1_steady, rcond=None)[0]
    c2 = np.linalg.lstsq(X, theta2_steady, rcond=None)[0]
    phi = (np.arctan2(c1[1], c1[0]) - np.arctan2(c2[1], c2[0])) % (2 * np.pi)

    omega_ds.append(omega_d)
    amps.append(amp)
    phases.append(phi)
omega_ds = np.array(omega_ds)
amps = np.array(amps)
amp_sds = np.array(amp_sds)
phases = np.array(phases)

top = amps > 6
w_res_amp = np.mean(omega_ds[top])
w_res_amp_err = np.std(omega_ds[top], ddof=1) / np.sqrt(np.sum(top))

mid = (phases > np.pi/4) & (phases < 3*np.pi/4)
phase_fit = linregress(omega_ds[mid], phases[mid])
w_res_phase = (np.pi/2 - phase_fit.intercept) / phase_fit.slope

plt.figure(figsize=(10, 5))
plt.plot(omega_ds, amps, 'bo')
plt.xlabel('omega_d')
plt.ylabel('A')
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(omega_ds, phases, 'bo')
plt.xlabel('omega_d')
plt.ylabel('phi')
plt.grid(True)
plt.show()