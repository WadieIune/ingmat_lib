"""Preparacion supervisada de series y funciones EMD/Hilbert.

El ejemplo evita dependencias externas de EMD. Para descomponer por EMD real,
instala `pip install -e .[signals]` y usa `empirical_mode_decomposition`.
"""

import numpy as np

from ingmat_finance.signals import series_to_supervised, instantaneous_frequency, extrema_indices


if __name__ == "__main__":
    t = np.linspace(0, 4 * np.pi, 200)
    signal = np.sin(t) + 0.25 * np.sin(5 * t)

    supervised = series_to_supervised(signal, n_in=3, n_out=2)
    print(supervised.head())

    minima, maxima, zeros = extrema_indices(signal)
    print("n_min/max/zero_cross:", len(minima), len(maxima), len(zeros))

    inst_freq = instantaneous_frequency(signal, dt=t[1] - t[0])
    print("Frecuencia instantanea media:", float(np.mean(inst_freq)))
