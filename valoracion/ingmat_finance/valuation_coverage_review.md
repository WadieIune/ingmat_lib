# Revision de cobertura `ingmat_finance/valuation`

## Resultado de la revision

| Elemento solicitado | Estado encontrado | Accion realizada | Archivos |
|---|---|---|---|
| Black-Scholes | Ya estaba implementado | Se mantiene | `src/ingmat_finance/valuation/black_scholes.py` |
| Binomial CRR | Ya estaba implementado | Se mantiene | `src/ingmat_finance/valuation/binomial.py` |
| Jarrow-Rudd | Ya estaba implementado | Se mantiene | `src/ingmat_finance/valuation/binomial.py` |
| Griegas | Estaban para Black-Scholes | Se amplia con contenedor y diferencias finitas | `black_scholes.py`, `greeks.py` |
| Heston | No estaba implementado | Se anade | `heston.py` |
| Merton Jump Diffusion | No estaba implementado | Se anade | `merton_jump.py` |
| Vol Smile | Solo habia volatilidad implicita puntual | Se anade smile, interpolacion y SVI raw | `vol_smile.py` |

## Nuevos modulos

- `heston.py`: parametros Heston, funcion caracteristica, probabilidades P1/P2 y precio call/put por integracion Fourier.
- `merton_jump.py`: parametros de Merton Jump Diffusion, funcion caracteristica y precio por mezcla Poisson de Black-Scholes.
- `greeks.py`: `Greeks`, griegas Black-Scholes agrupadas y griegas numericas por diferencias finitas.
- `vol_smile.py`: construccion de sonrisa de volatilidad implicita, log-moneyness, interpolacion y ajuste SVI raw.

## Nuevo ejemplo

```bash
python examples/17_advanced_valuation_models.py
```

Incluye Heston, Merton Jump, Greeks y sonrisa implicita generada desde precios Merton con ajuste SVI.

## Nueva documentacion

```text
docs/appendix_valuation_modelos_avanzados.tex
```

## Tests anadidos

```text
tests/test_advanced_valuation.py
```

Pruebas cubiertas:

- Merton con intensidad cero converge a Black-Scholes.
- Heston con vol-of-vol casi cero converge a Black-Scholes.
- Greeks analiticas y numericas son consistentes.
- Una sonrisa plana generada con Black-Scholes recupera la volatilidad original.
- SVI produce volatilidades ajustadas positivas.

Resultado de la bateria completa:

```text
21 passed
```
