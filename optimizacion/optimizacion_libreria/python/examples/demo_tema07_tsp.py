import numpy as np
from optimlib import tsp_bruteforce, held_karp_tsp

D = np.array([[0,10,15,20,25], [10,0,35,25,30], [15,35,0,30,20], [20,25,30,0,18], [25,30,20,18,0]], dtype=float)
print('Fuerza bruta:', tsp_bruteforce(D).x, tsp_bruteforce(D).fun)
print('Held-Karp:', held_karp_tsp(D).x, held_karp_tsp(D).fun)
