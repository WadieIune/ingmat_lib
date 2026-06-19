import numpy as np
from mna2.pde import wave_explicit_dirichlet
from mna2.elliptic import poisson_iterative

zero = lambda t: np.zeros_like(t, dtype=float)
U, x, t, lam = wave_explicit_dirichlet(2.0, lambda x: np.sin(np.pi*x), lambda x: 0*x, zero, zero, 0.0, 1.0, 20, 1.0, 40)
print('wave lambda=', lam, 'error=', np.max(np.abs(U[:, -1] - np.sin(np.pi*x))))

f = lambda x, y: x*np.exp(y)
bottom = lambda x: x
top = lambda x: x*np.exp(1)
left = lambda y: 0*y
right = lambda y: 2*np.exp(y)
res = poisson_iterative(f, bottom, top, left, right, 0, 2, 0, 1, 20, 10, method='sor', omega=1.4, tol=1e-8)
print('poisson iterations=', res.iterations, 'increment=', res.increment)
