# IngMat EDAS/EDE Library

Repositorio didáctico para la asignatura **Ecuaciones Diferenciales Estocásticas y Aplicaciones**. Incluye resúmenes en LaTeX y scripts de Python organizados por tema.

> Estado: primera versión de trabajo preparada a partir del material aportado. Los temas 04 y 09 no venían como apuntes completos en los archivos subidos; se han dejado cubiertos con un resumen operativo basado en la ruta de aprendizaje y en los scripts/notas disponibles, para que puedan completarse cuando se añadan los PDF específicos.

## Estructura

```text
IngMat-EDES-Library/
├── docs/latex/                 # Resúmenes por tema en LaTeX
│   ├── main.tex                # Documento maestro
│   └── temaXX_*.tex
├── examples/                   # Scripts ejecutables por tema
├── src/ingmat_edas/            # Librería Python reutilizable
├── tests/                      # Pruebas básicas
├── pyproject.toml              # Configuración del paquete
└── FUENTES.md                  # Trazabilidad del material utilizado
```

## Instalación local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Ejecutar ejemplos

Cada ejemplo guarda figuras en `outputs/`.

```bash
python examples/tema01_variables.py
python examples/tema03_wiener_poisson.py
python examples/tema04_monte_carlo_eda.py
python examples/tema06_densidad_riccati.py
python examples/tema08_integrales_ito.py
python examples/tema10_vasicek.py
```

## Compilar los apuntes LaTeX

Desde la raíz del repositorio:

```bash
cd docs/latex
pdflatex main.tex
pdflatex main.tex
```

También puede usarse `latexmk -pdf main.tex` si está instalado.

## Subir a Git

```bash
git init
git add .
git commit -m "Primera version de la libreria EDAS/EDE"
git branch -M main
git remote add origin <URL_DEL_REPOSITORIO>
git push -u origin main
```

## Convenciones

- `EDA`: ecuación diferencial aleatoria con incertidumbre en parámetros, condiciones iniciales o coeficientes.
- `EDE`: ecuación diferencial estocástica, donde la incertidumbre aparece mediante ruido, normalmente `dW(t)`.
- `PE`: proceso estocástico.
- `1-FDP` o `1-PDF`: primera función de densidad de probabilidad de un PE.
- `MTV/RVT`: método de transformación de variables/vectores aleatorios.
