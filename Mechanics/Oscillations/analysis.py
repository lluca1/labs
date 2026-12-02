import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
df = pd.read_csv('data/undamped_natural_freq_py.csv', sep=';', decimal=',')
omegas = []
for r in range(1,7):
    run = df[[f't_{r}',f'theta1_{r}']].dropna()
    t = run[f't_{r}'].to_numpy()
    theta = run[f'theta1_{r}'].to_numpy()
    peaks, _ = find_peaks(theta, prominence=0.1)
    delta_t = np.diff(t[peaks])
    mean_t = np.mean(delta_t)
    omega = 2 * np.pi / mean_t
    omegas.append(omega)
    if r == 4:
        plt.figure(figsize=(10,5))
        plt.plot(run[f't_{r}'],run[f'theta1_{r}'], 'b-')
        plt.plot(t[peaks], theta[peaks], 'ro-')
        plt.grid(True)
        plt.show()
    

print("Angular frequency for runs:", omegas)
