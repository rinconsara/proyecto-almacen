# Análisis de la capacidad de un almacén automatizado mediante álgebra lineal

Proyecto final de Álgebra Lineal — Universidad de las Américas Puebla, Otoño 2026.
Docente: Andreiv Domínguez Martínez.

**Autores:** Cristian Antonio Aragón Castilla (189710), Alejandro Chapa Levet (189005), Sara Rincón Cruz (188630).

## ¿Qué hace?
Modela tres rutas de paquetes (pequeños, medianos, grandes) que comparten tres recursos
(banda de inducción, estación de clasificación, robot de carga) con `T(x) = A x`.
Resuelve `A x = b` (b = 85 % de la capacidad efectiva) con una rutina propia de Gauss-Jordan,
la compara con la solución exacta (fracciones) y con NumPy, y evalúa escenarios
(temporada alta, mantenimiento del robot, cuatro recursos por mínimos cuadrados),
una simulación de 10 000 horas y un análisis de sensibilidad.

## Estructura
```
src/algebra.py     Gauss-Jordan, rango, nulidad, determinante e inversa exactos
src/analisis.py    Resuelve, valida, simula y guarda results/resultados.json
src/figuras.py     Genera las figuras en figures/
data/              matriz_A.csv, capacidad.csv, recurso_extra.csv, parametros_fuentes.csv
results/           Salidas de analisis.py
figures/           Figuras (PDF y PNG)
informe/           informe.tex y informe.pdf (informe final)
```

## Reproducir los resultados
Requiere Python 3.12 o superior.
```bash
git clone https://github.com/rinconsara/proyecto-almacen.git
cd proyecto-almacen
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/analisis.py && python src/figuras.py
```
Las simulaciones usan la semilla 2026, por lo que los resultados son idénticos.
Resultado esperado: `x* = (452.94, 245.44, 115.87)` paquetes/h, `rango(A) = 3`, `kappa_2(A) = 18.71`.

## Compilar el informe (opcional)
```bash
cd informe && xelatex informe.tex && xelatex informe.tex
```

## Datos y licencia
Los parámetros son ilustrativos (tasas publicadas más supuestos documentados en
`data/parametros_fuentes.csv`); no provienen de un almacén real ni contienen datos personales.
Licencia del código: MIT.
