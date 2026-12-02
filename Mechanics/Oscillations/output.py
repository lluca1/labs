import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress

os.makedirs('output', exist_ok=True)
report_lines = []

# first assignment undamped oscillations
undamped_runs = pd.read_csv('data/undamped_natural_freq_py.csv', sep=';', decimal=',')
undamped_omegas = []

for r in range(1, 7):
    run = undamped_runs[[f't_{r}', f'theta1_{r}']].dropna()
    t = run[f't_{r}'].to_numpy()
    theta = run[f'theta1_{r}'].to_numpy()
    peaks, _ = find_peaks(theta, prominence=0.1)
    delta_t = np.diff(t[peaks])
    mean_t = np.mean(delta_t)
    omega = 2 * np.pi / mean_t
    undamped_omegas.append(omega)

    if r == 1:
        plt.figure(figsize=(10, 5))
        plt.plot(t, theta, 'b-', label='theta1')
        plt.plot(t[peaks], theta[peaks], 'ro-', label='peaks')
        plt.xlabel('t (s)')
        plt.ylabel('theta1 (rad)')
        plt.title(f'Undamped oscillation run {r}')
        plt.legend()
        plt.grid(True)
        plt.savefig('output/undamped_run1_peaks.png', dpi=300, bbox_inches='tight')
        plt.show()

mean_w0 = np.mean(undamped_omegas)
std_w0 = np.std(undamped_omegas, ddof=1)
report_lines.append('=== assignment 1: undamped oscillations ===')
report_lines.append(f'mean omega: {mean_w0:.6f} rad/s')
report_lines.append(f'std dev omega: {std_w0:.6f} rad/s')
report_lines.append('per run omegas: ' + ', '.join(f'{w:.6f}' for w in undamped_omegas))
report_lines.append('')

# second assignment damped oscillations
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

    if r == 1:
        plt.figure(figsize=(10, 5))
        plt.plot(t[peaks], ln_theta_peaks, 'bo', label='ln(peaks)')
        plt.plot(t[peaks], fit_line, 'r--', label='linear fit')
        plt.xlabel('t (s)')
        plt.ylabel('ln(theta1_peak)')
        plt.title(f'Damped semilog peak decay run {r}')
        plt.legend()
        plt.grid(True)
        plt.savefig('output/damped_run1_semilog.png', dpi=300, bbox_inches='tight')
        plt.show()

mean_gamma = np.mean(damped_gammas)
std_gamma = np.std(damped_gammas, ddof=1)
report_lines.append('=== assignment 2: damped oscillations ===')
report_lines.append(f'mean gamma: {mean_gamma:.6f} s^-1')
report_lines.append(f'std dev gamma: {std_gamma:.6f} s^-1')
report_lines.append('per run gammas: ' + ', '.join(f'{g:.6f}' for g in damped_gammas))
report_lines.append('')

# third assignment driven oscillations
run_number = 40
driven_runs = pd.read_csv('data/driven_freq_combined_py.csv', sep=';', decimal=',')
sample_run = driven_runs[[f't_{run_number}', f'theta1_{run_number}', f'theta2_{run_number}']].dropna()

plt.figure(figsize=(10, 5))
plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta1_{run_number}'], 'r-', label='theta1')
plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta2_{run_number}'], 'b-', label='theta2')
plt.axvline(10, color='k', linestyle='--', label='steady state cutoff (t=10s)')
plt.xlabel('t (s)')
plt.ylabel('angle (rad)')
plt.title(f'Driven oscillation sample run {run_number}')
plt.legend()
plt.grid(True)
plt.savefig(f'output/driven_sample_run{run_number}.png', dpi=300, bbox_inches='tight')
plt.show()

omega_ds = []
amps = []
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

    t1 = t_steady[th1_peaks]
    t2 = t_steady[th2_peaks]

    # calculate phase for first because it probably settled
    # first peak diff modulo one driving period to match cycle
    dt = (t1[0] - t2[0]) % (2 * np.pi / omega_d)
    # convert dt to radians
    phi = (dt * omega_d) % (2 * np.pi)

    omega_ds.append(omega_d)
    amps.append(amp)
    phases.append(phi)

order = np.argsort(omega_ds)
w_sorted = np.array(omega_ds)[order]
a_sorted = np.array(amps)[order]
max_idx = np.argmax(a_sorted)
w_res_approx = w_sorted[max_idx]
max_amp = a_sorted[max_idx]

plt.figure(figsize=(10, 5))
plt.plot(omega_ds, amps, 'bo')
plt.xlabel('omega_d (rad/s)')
plt.ylabel('amplitude a (rad)')
plt.title('Steady state amplitude vs driving frequency')
plt.grid(True)
plt.savefig('output/driven_amplitude_vs_omega.png', dpi=300, bbox_inches='tight')
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(omega_ds, phases, 'bo')
plt.xlabel('omega_d (rad/s)')
plt.ylabel('phase lag phi (rad)')
plt.title('Steady state phase lag vs driving frequency')
plt.grid(True)
plt.savefig('output/driven_phase_vs_omega.png', dpi=300, bbox_inches='tight')
plt.show()

report_lines.append('=== assignment 3: driven oscillations ===')
report_lines.append(f'approx omega_res (max amplitude grid point): {w_res_approx:.6f} rad/s (max a = {max_amp:.6f} rad)')
report_lines.append('')
report_lines.append('run | omega_d (rad/s) | amplitude (rad) | phase phi (rad)')
for r, wd, a, p in zip(range(1, 52), omega_ds, amps, phases):
    report_lines.append(f'{r:3d} | {wd:15.6f} | {a:15.6f} | {p:15.6f}')

with open('output/report_results.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))

print("saved figures and summary to 'output/report_results.txt'.")