import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import linregress

# all paths relative to the folder this script is in,
# so it works no matter which folder you run it from
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, 'data')
output_dir = os.path.join(script_dir, 'output')

# =============================================================================
# CALCULATIONS
# =============================================================================

# FIRST ASSIGNMENT - UNDAMPED OSCILLATIONS

# FINDING OMEGA

undamped_runs = pd.read_csv(os.path.join(data_dir, 'undamped_natural_freq_py.csv'), sep=';', decimal=',')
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

    # keep run 1 for the example plot at the end
    if r == 1:
        undamped_t1, undamped_theta1, undamped_peaks1 = t, theta, peaks

mean_w0 = np.mean(undamped_omegas)
sderror_w0 = np.std(undamped_omegas, ddof=1) / np.sqrt(6)

# SECOND ASSIGNMENT - DAMPED OSCILLATIONS

damped_runs = pd.read_csv(os.path.join(data_dir, 'damped_natural_freq_py.csv'), sep=';', decimal=',')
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

    # keep run 1 for the semilog plot at the end
    if r == 1:
        damped_tpeaks1, damped_lnpeaks1, damped_fit1 = t[peaks], ln_theta_peaks, fit_line

mean_gamma = np.mean(damped_gammas)
sderror_gamma = np.std(damped_gammas, ddof=1) / np.sqrt(6)

# THIRD ASSIGNMENT - DRIVEN OSCILLATIONS

# SAMPLE RUN (for the example plot at the end)
run_number = 40
driven_runs = pd.read_csv(os.path.join(data_dir, 'driven_freq_combined_py.csv'), sep=';', decimal=',')
sample_run = driven_runs[[f't_{run_number}', f'theta1_{run_number}', f'theta2_{run_number}']].dropna()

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


# =============================================================================
# OUTPUT FOLDERS (one per assignment, same layout as output.py)
# =============================================================================

out_a1 = os.path.join(output_dir, 'assignment_1_undamped')
out_a2 = os.path.join(output_dir, 'assignment_2_damped')
out_a3 = os.path.join(output_dir, 'assignment_3_driven')
for folder in (out_a1, out_a2, out_a3):
    os.makedirs(folder, exist_ok=True)


def write_results(folder, lines):
    """Write a list of text lines to report_results.txt in the given folder."""
    with open(os.path.join(folder, 'report_results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


# =============================================================================
# RESULTS SAVED TO TEXT FILES
# =============================================================================

# Assignment 1: natural frequency (mean of 6 runs +/- standard error),
# and the period between successive peaks per run
# (shows whether the frequency changes with time - manual question)
a1_lines = [
    '=== Assignment 1: undamped ===',
    f'Mean omega_0 (rad/s): {mean_w0:.4f}',
    f'Standard error in omega_0 (rad/s): {sderror_w0:.4f}',
    'Per-run omega (rad/s): ' + ', '.join(f'{w:.3f}' for w in undamped_omegas),
    '',
    'Periods between successive peaks (s):',
]
for r, dt_run in enumerate(delta_ts, start=1):
    a1_lines.append(f'Run {r}: ' + ', '.join(f'{d:.2f}' for d in dt_run))
write_results(out_a1, a1_lines)

# Assignment 2: damping factor from the semilog slope (mean of 6 runs +/- standard error)
a2_lines = [
    '=== Assignment 2: damped ===',
    f'Mean gamma (1/s): {mean_gamma:.4f}',
    f'Standard error in gamma (1/s): {sderror_gamma:.4f}',
    'Per-run gamma (1/s): ' + ', '.join(f'{g:.3f}' for g in damped_gammas),
]
write_results(out_a2, a2_lines)

# Assignment 3:
#  3d - resonance frequency from the amplitude graph (mean omega_d of runs with A > 6 rad)
#  3e - resonance frequency from the phase graph (line through pi/4 < phi < 3pi/4 crosses pi/2)
#  3g - level A_max/sqrt(2) at which to read the peak width (gamma = width / 2)
#  plus a table of all runs
a3_lines = [
    '=== Assignment 3: driven ===',
    f'Runs on top of the peak (A > 6 rad): {np.sum(top)}',
    f'omega_res from amplitude (rad/s): {w_res_amp:.4f} +/- {w_res_amp_err:.4f}',
    f'Runs used for phase line: {np.sum(mid)}',
    f'omega_res from phase (rad/s): {w_res_phase:.4f}',
    f'Half-width level A_max/sqrt(2) (rad): {np.max(amps) / np.sqrt(2):.3f}',
    '',
    'run | omega_d (rad/s) | A (rad) | sd A (rad) | phi (rad)',
]
for r in range(len(omega_ds)):
    a3_lines.append(f'{r + 1:3d} | {omega_ds[r]:15.3f} | {amps[r]:7.3f} | {amp_sds[r]:10.3f} | {phases[r]:9.3f}')
write_results(out_a3, a3_lines)


# =============================================================================
# PLOTS (saved, not shown)
# =============================================================================

# report style: near-square figures, readable fonts, light grid,
# colour-blind-safe colours, no titles (the caption goes in the report)
plt.rcParams.update({
    'figure.figsize': (5.5, 4.5),
    'font.size': 12,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'legend.frameon': False,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
BLUE, ORANGE = '#0072B2', '#D55E00'


def save(folder, name):
    """Save the current figure as PNG (for Word) and PDF (vector, for LaTeX), then close it."""
    base = os.path.join(folder, name)
    plt.savefig(base + '.png')
    plt.savefig(base + '.pdf')
    plt.close()


# Fig. 1 - Assignment 1: run 1 without magnet, with its peaks marked.
# The peaks lie on a straight line -> linear (dry friction) damping.
plt.figure()
plt.plot(undamped_t1, undamped_theta1, '-', color=BLUE, label=r'$\theta_1$')
plt.plot(undamped_t1[undamped_peaks1], undamped_theta1[undamped_peaks1], 'o', color=ORANGE, label='peaks')
plt.axhline(0, color='k', linewidth=0.8)
plt.xlim(0, None)
plt.xlabel(r'$t$ (s)')
plt.ylabel(r'$\theta_1$ (rad)')
plt.legend(loc='upper right')
save(out_a1, 'undamped_run1_peaks')

# Fig. 2 - Assignment 2: semilog plot of the peaks of run 1 with the linear fit.
# Slope = -gamma.
plt.figure()
plt.plot(damped_tpeaks1, damped_lnpeaks1, 'o', color=BLUE, label='peaks')
plt.plot(damped_tpeaks1, damped_fit1, '--', color=ORANGE, label='linear fit')
plt.xlim(0, None)
plt.xlabel(r'$t$ (s)')
plt.ylabel(r'$\ln(\theta_{\mathrm{peak}}\,/\,1\,\mathrm{rad})$')
plt.legend(loc='upper right')
save(out_a2, 'damped_run1_semilog')

# Fig. 3 - Assignment 3: sample driven run (run 40), oscillator and drive.
# Dashed line = start of the steady-state part used in the analysis (t = 10 s).
plt.figure()
plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta1_{run_number}'], '-', color=BLUE, label=r'$\theta_1$ (disc)')
plt.plot(sample_run[f't_{run_number}'], sample_run[f'theta2_{run_number}'], '-', color=ORANGE, label=r'$\theta_2$ (drive)')
plt.axvline(10, color='k', linestyle='--', linewidth=1, label='steady-state cutoff')
plt.xlim(0, None)
plt.xlabel(r'$t$ (s)')
plt.ylabel('angle (rad)')
plt.legend(loc='lower left', ncol=3, bbox_to_anchor=(0, 1.0))
save(out_a3, 'driven_sample_run40')

# Fig. 4 - Assignment 3c/3d/3g: amplitude vs driving frequency, with error bars.
# Dashed line at A_max/sqrt(2): its two crossings give the peak width = 2*gamma.
plt.figure()
plt.errorbar(omega_ds, amps, yerr=amp_sds, fmt='o', color=BLUE, elinewidth=0.8, capsize=2, label='measurements')
plt.axhline(np.max(amps) / np.sqrt(2), color='k', linestyle='--', linewidth=1, label=r'$A_{\mathrm{max}}/\sqrt{2}$')
plt.ylim(0, None)
plt.xlabel(r'$\omega_d$ (rad/s)')
plt.ylabel(r'$A$ (rad)')
plt.legend(loc='upper left')
save(out_a3, 'driven_amplitude_vs_omega')

# Fig. 5 - Assignment 3c/3e: phase lag vs driving frequency.
# Dashed line at pi/2: where the points cross it is the resonance frequency.
plt.figure()
plt.plot(omega_ds, phases, 'o', color=BLUE, label='measurements')
plt.axhline(np.pi / 2, color='k', linestyle='--', linewidth=1, label=r'$\varphi = \pi/2$')
plt.yticks([0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi], ['0', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'])
plt.ylim(0, 3.5)
plt.xlabel(r'$\omega_d$ (rad/s)')
plt.ylabel(r'$\varphi$ (rad)')
plt.legend(loc='upper left')
save(out_a3, 'driven_phase_vs_omega')