# %% md 1
# # Calculo de $j^{\ast}$ y $V_0$

# %% cell 2
import numpy as np
from scipy.special import comb

def calculate_j_star(u, d, K, S_0, n, r):
    if d >= u:
        raise ValueError("d debe ser menor que u para que la fórmula tenga sentido.")
    j_star = np.ceil(np.log(K / (u**n * S_0)) / np.log(d / u))
    return int(j_star)

def calculate_V0(u, d, K, S_0, n, r):
    q_star = (np.exp(r) - d) / (u - d)
    j_star = calculate_j_star(u, d, K, S_0, n, r)
    V_0 = np.exp(-r * n) * np.sum([comb(n, j) * (q_star ** (n - j)) * ((1 - q_star) ** j) *
            np.maximum((u ** (n - j)) * (d ** j) * S_0 - K, 0) for j in range(j_star + 1)])
    return V_0



# %% md 3
# # Ejemplo de llamada

# %% cell 4
# Ejemplo de uso
u, d = 1.1, 0.9
S_0, K = 100, 105
n = 3 #T=n
r = 0.05

V_0 = calculate_V0(u, d, K, S_0, n, r)
print(f'El valor de la opción V_0 es: {V_0:0.2f}')

# %% md 5
# # Generación de lista de los elementos del árbol binario

# %% cell 6
import numpy as np

q_star = (np.exp(r) - d) / (u - d)


A = [list(range(1, i + 1)) for i in range(1, n + 2)]
A[n] = [np.maximum((u ** (n - j)) * (d ** j) * S_0 - K, 0) for j in range(n + 1)] # Faltaba 'for' después de la coma
for i in range(n-1, -1, -1):
    A[i] = list(np.exp(-r) * (q_star * np.array(A[i+1][:-1]) + (1 - q_star) * np.array(A[i+1][1:])))
print(A)

# %% md 7
# # Grafo del árbol bianrio utilizando la lista generada

# %% cell 8
import matplotlib.pyplot as plt
import networkx as nx

# Construir el árbol como grafo
G = nx.DiGraph()

# Agregar nodos y bordes con etiquetas
pos = {}  # Posiciones para los nodos para visualizar
labels = {}  # Etiquetas para los nodos
for i in range(len(A)):
    for j in range(len(A[i])):
        node_label = f'{A[i][j]:.2f}'
        G.add_node((i, j), label=node_label)
        labels[(i, j)] = node_label
        if i < len(A) - 1:  # Asegurar que no estamos en el último nivel
            G.add_edge((i + 1, j), (i, j), weight=f'{q_star:.3f}')
            G.add_edge((i + 1, j + 1), (i, j), weight=f'{1-q_star:.3f}')
        # Posiciones para dibujar (estilizar como árbol)
        pos[(i, j)] = (i - 2 * j, -i)

# Dibujar el grafo
plt.figure(figsize=(8, 5))
nx.draw(G, pos, with_labels=True, labels=labels, node_size=3000, node_color='skyblue', font_size=10, font_color='black')
edge_labels = {(u, v): d['weight'] for u, v, d in G.edges(data=True)}  # Etiquetas para las aristas
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')
plt.title('Árbol Binomial de Opciones')
plt.show()


# %% md 9
# # Segundo grafo del árbol bianrio utilizando la lista generada

# %% cell 10
import matplotlib.pyplot as plt
import networkx as nx

# Construir el árbol como grafo
G = nx.DiGraph()

# Agregar nodos y bordes con etiquetas
pos = {}  # Posiciones para los nodos para visualizar
labels = {}  # Etiquetas para los nodos
for i in range(len(A)):
    for j in range(len(A[i])):
        node_label = f'{A[i][j]:.2f}'
        G.add_node((i, j), label=node_label)
        labels[(i, j)] = node_label
        if i < len(A) - 1:  # Asegurar que no estamos en el último nivel
            G.add_edge((i + 1, j), (i, j), weight=f'{q_star:.2f}')
            G.add_edge((i + 1, j + 1), (i, j), weight=f'{1-q_star:.2f}')
        # Posiciones para dibujar (rotación de 180 grados)
        pos[(i, j)] = (i, -j+i/2)  # Reflejar en ambos ejes para 90 grados

# Dibujar el grafo
plt.figure(figsize=(8, 5))
nx.draw(G, pos, with_labels=True, labels=labels, node_size=3000, node_color='skyblue', font_size=10, font_color='black')
edge_labels = {(u, v): d['weight'] for u, v, d in G.edges(data=True)}  # Etiquetas para las aristas
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red')
plt.title('Árbol Binomial de Opciones')
plt.show()


# %% md 11
# # Código de algoritmo Hull-White

# %% cell 12
import numpy as np

S=np.array([29.56,30.125,28.56,27.50,28.125,27.44,
27.06,27.125,28.69,27.94,27.25])

U=S[1:]/S[:-1]-1
mu=np.mean(U)
sigma=np.std(U,ddof=1)#S con N-1=N-ddof

u=1+mu+sigma
d=1+mu-sigma

print(f'u={u:0.5f} y d={d:0.5f}')
