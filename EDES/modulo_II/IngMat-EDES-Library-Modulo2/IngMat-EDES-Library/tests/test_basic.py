import numpy as np

from ingmat_edas.rde import linear_decay_solution, riccati_solution, sis_solution
from ingmat_edas.sde import vasicek_moments


def test_linear_decay_initial_condition():
    t = np.array([0.0, 1.0])
    sol = linear_decay_solution(t, np.array([2.0, 3.0]), a=5.0, b=0.1)
    np.testing.assert_allclose(sol[:, 0], [2.0, 3.0])


def test_riccati_initial_condition():
    x0 = np.array([0.5, 1.0])
    sol = riccati_solution([0.0, 1.0], x0, a=0.8)
    np.testing.assert_allclose(sol[:, 0], x0)


def test_sis_initial_condition():
    s0 = np.array([0.4, 0.7])
    sol = sis_solution([0.0, 1.0], s0, gamma=np.array([0.2, 0.3]), beta=np.array([0.5, 0.6]))
    np.testing.assert_allclose(sol[:, 0], s0)


def test_vasicek_initial_moments():
    mean, var = vasicek_moments([0.0], alpha=0.5, r_equilibrium=0.03, sigma=0.01, r0=0.04)
    np.testing.assert_allclose(mean, [0.04])
    np.testing.assert_allclose(var, [0.0])
