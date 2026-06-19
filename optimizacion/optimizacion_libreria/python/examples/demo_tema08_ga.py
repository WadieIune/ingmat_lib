import numpy as np
from optimlib import genetic_tsp, knapsack_ga

D = np.array([[0,10,15,20,25], [10,0,35,25,30], [15,35,0,30,20], [20,25,30,0,18], [25,30,20,18,0]], dtype=float)
print('GA TSP:', genetic_tsp(D, population_size=20, generations=30, seed=1).x)
values = [7, 9, 10, 10, 8]
weights = [1, 2, 1.5, 3, 5]
print('Mochila:', knapsack_ga(values, weights, capacity=7, population_size=20, generations=30, seed=2).x)
