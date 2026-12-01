"""Rutinas de álgebra lineal implementadas desde cero para el proyecto.

Incluye:
  * gauss_jordan: forma escalonada reducida (RREF) con pivoteo parcial.
  * rango / nulidad: número de pivotes y n - rango (teorema rango-nulidad).
  * resolver_gauss_jordan: solución de Ax = b reduciendo [A | b] -> [I | x].
  * gauss_jordan_exacto: misma reducción en aritmética racional exacta
    (fractions.Fraction), registrando cada operación elemental.
  * inversa_exacta: inversa por [A | I] -> [I | A^-1] con fracciones.
  * determinante_exacto: determinante por eliminación con fracciones.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def gauss_jordan(M: np.ndarray, tol: float = 1e-12):
    """Reduce M a su forma escalonada reducida por filas (RREF).

    Usa pivoteo parcial (pivote de mayor valor absoluto en la columna).
    Devuelve (R, pivotes), con R la RREF y pivotes las columnas pivote.
    """
    R = np.array(M, dtype=float, copy=True)
    m, n = R.shape
    fila = 0
    pivotes = []
    for col in range(n):
        if fila >= m:
            break
        p = fila + int(np.argmax(np.abs(R[fila:, col])))   # pivote de mayor magnitud
        if abs(R[p, col]) < tol:
            continue                                        # columna sin pivote
        if p != fila:
            R[[fila, p]] = R[[p, fila]]                     # intercambiar filas
        R[fila] = R[fila] / R[fila, col]                    # pivote = 1
        for i in range(m):
            if i != fila and R[i, col] != 0.0:
                R[i] = R[i] - R[i, col] * R[fila]           # anular la columna
        pivotes.append(col)
        fila += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivotes


def rango(M: np.ndarray, tol: float = 1e-12) -> int:
    """Rango = número de pivotes de la forma escalonada reducida."""
    _, pivotes = gauss_jordan(M, tol)
    return len(pivotes)


def nulidad(M: np.ndarray, tol: float = 1e-12) -> int:
    """Nulidad = n - rango (teorema rango-nulidad)."""
    return np.asarray(M).shape[1] - rango(M, tol)


def resolver_gauss_jordan(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Resuelve Ax = b con A cuadrada mediante [A | b] -> [I | x].

    Verifica el criterio de Rouché-Frobenius antes de devolver la solución.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    n = A.shape[1]
    r_A, r_Ab = rango(A), rango(np.hstack([A, b]))
    if r_A != r_Ab:
        raise ValueError(f"Sistema incompatible: rango(A)={r_A}, rango([A|b])={r_Ab}")
    if r_A < n:
        raise ValueError(f"Infinitas soluciones: rango(A)={r_A} < n={n}")
    R, _ = gauss_jordan(np.hstack([A, b]))
    return R[:n, -1]


# ---------------------------------------------------------------------------
# Versión exacta (fracciones) para el desarrollo "a mano" del reporte
# ---------------------------------------------------------------------------
def _a_fraccion(v) -> Fraction:
    return Fraction(str(v)).limit_denominator(10**9)


def gauss_jordan_exacto(Ab):
    """Gauss-Jordan sin pivoteo en aritmética racional exacta.

    Devuelve (R, pasos), con pasos = lista de (descripción, matriz).
    """
    R = [[_a_fraccion(v) for v in fila] for fila in Ab]
    m, n = len(R), len(R[0])
    pasos = []
    fila = 0
    for col in range(n - 1):
        if fila >= m:
            break
        if R[fila][col] == 0:
            cand = [i for i in range(fila + 1, m) if R[i][col] != 0]
            if not cand:
                continue
            R[fila], R[cand[0]] = R[cand[0]], R[fila]
            pasos.append((f"F{fila+1} <-> F{cand[0]+1}", [r[:] for r in R]))
        piv = R[fila][col]
        if piv != 1:
            R[fila] = [v / piv for v in R[fila]]
            pasos.append((f"F{fila+1} <- (1/{piv}) F{fila+1}", [r[:] for r in R]))
        ops = []
        for i in range(m):
            if i != fila and R[i][col] != 0:
                k = R[i][col]
                R[i] = [a - k * c for a, c in zip(R[i], R[fila])]
                ops.append(f"F{i+1} <- F{i+1} - ({k}) F{fila+1}")
        if ops:
            pasos.append(("; ".join(ops), [r[:] for r in R]))
        fila += 1
    return R, pasos


def inversa_exacta(A):
    """Inversa exacta de A (cuadrada) con [A | I] -> [I | A^-1] en fracciones."""
    n = len(A)
    Ab = [list(map(_a_fraccion, fila)) + [Fraction(int(i == j)) for j in range(n)]
          for i, fila in enumerate(A)]
    R, _ = gauss_jordan_exacto(Ab)
    return [fila[n:] for fila in R]


def determinante_exacto(A) -> Fraction:
    """Determinante por eliminación gaussiana con fracciones."""
    M = [[_a_fraccion(v) for v in fila] for fila in A]
    n = len(M)
    det = Fraction(1)
    for col in range(n):
        p = next((i for i in range(col, n) if M[i][col] != 0), None)
        if p is None:
            return Fraction(0)
        if p != col:
            M[col], M[p] = M[p], M[col]
            det = -det
        det *= M[col][col]
        for i in range(col + 1, n):
            k = M[i][col] / M[col][col]
            M[i] = [a - k * c for a, c in zip(M[i], M[col])]
    return det
