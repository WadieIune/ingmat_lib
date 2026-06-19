import numpy as np
from optimlib import pso, ant_colony_tsp

f = lambda x: -(np.sin(2*x[0]) + np.cos(x[1]))  # minimizamos el negativo para maximizar la funcion original
res = pso(f, bounds=[[-np.pi, np.pi], [-np.pi, np.pi]], n_particles=50, max_iter=50, seed=3)
print('PSO max aproximado:', res.x, -res.fun)

D = np.array([[0,10,15,20,25], [10,0,35,25,30], [15,35,0,30,20], [20,25,30,0,18], [25,30,20,18,0]], dtype=float)
print('ACO TSP:', ant_colony_tsp(D, n_ants=20, n_iter=40, seed=4).x)
