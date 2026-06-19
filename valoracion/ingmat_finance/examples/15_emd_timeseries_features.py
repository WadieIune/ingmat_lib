import numpy as np

from ingmat_finance.timeseries import empirical_mode_decomposition, instantaneous_frequency, series_to_supervised

n = 300
t = np.linspace(0, 6 * np.pi, n)
signal = np.sin(8 * t) + 0.5 * np.sin(2 * t) + 0.02 * t
result = empirical_mode_decomposition(signal, max_imfs=3, max_siftings=50)
print("IMFs extraidas:", result.imfs.shape)
print("residual primeros 5:", np.round(result.residual[:5], 6))
print("siftings:", result.n_siftings)

freq = instantaneous_frequency(result.imfs, dt=t[1] - t[0])
print("frecuencia instantanea shape:", freq.shape)

supervised = series_to_supervised(signal.reshape(-1, 1), n_in=5, n_out=1)
print("dataset supervisado:", supervised.shape)
