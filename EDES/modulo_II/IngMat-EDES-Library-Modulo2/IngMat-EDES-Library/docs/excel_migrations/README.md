# Migracion Excel -> Python: Modulo 2

Este directorio documenta como se han traducido las hojas Excel aportadas a scripts Python dentro de `examples/modulo02_finanzas/` y a funciones reutilizables en `src/calculo_estocasticos_finanzas/`.

| Excel | Traduccion Python | Comentario |
|---|---|---|
| `delta_t camino aleatorio (camino browniano 1).xlsx` | `simulate_rescaled_random_walk` | Aproximacion del Browniano desde saltos `+-sqrt(dt)`. |
| `simulacion browniano con normales.xlsx` | `simulate_brownian_motion` | Incrementos normales independientes. |
| `browniano 2D.xlsx` | `simulate_correlated_brownian_2d` | Dos Brownianos con correlacion `rho`. |
| `poisson simulando tiempos entre saltos en vez de las posiciones.xlsx` | `simulate_poisson_interarrivals` | Interarribos exponenciales y conteos acumulados. |
| `integral estocastica.xlsx` | `simulate_integral_t_dW`, `simulate_integral_W_dW` | Sumas de Ito con puntos izquierdos. |
| `sorteo cadena markov discreta.xlsx` | `simulate_markov_chain` | Sorteo por funcion de distribucion acumulada en cada fila de P. |
| `Ejercicio 1 Examen Continuos.xlsx` | `brownian_bridge_from_motion` | Puente Browniano estandar y distribuciones en t=0.4, 0.8. |
| `Ejercicio 2 Examen Continuos.xlsx` | `heston_call_mc` | Call europea bajo Heston por Monte Carlo. |

Los scripts guardan figuras en `outputs/modulo02_finanzas/` y usan semillas aleatorias para facilitar reproducibilidad.
