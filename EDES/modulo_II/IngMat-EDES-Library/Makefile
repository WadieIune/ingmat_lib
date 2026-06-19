.PHONY: test examples latex

test:
	pytest -q

examples:
	python examples/tema01_variables.py
	python examples/tema02_vectores.py
	python examples/tema03_wiener_poisson.py
	python examples/tema04_monte_carlo_eda.py
	python examples/tema05_media_cuadratica.py
	python examples/tema06_densidad_riccati.py
	python examples/tema07_sis_aleatorio.py
	python examples/tema08_integrales_ito.py
	python examples/tema09_euler_maruyama.py
	python examples/tema10_vasicek.py

latex:
	cd docs/latex && pdflatex main.tex && pdflatex main.tex


pdf-modulo2:
	cd docs/latex/modulo02_finanzas && pdflatex main.tex && pdflatex main.tex
