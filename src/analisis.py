"""Análisis de la capacidad de un almacén automatizado mediante álgebra lineal.

Ejecutar desde la raíz del repositorio:
    python src/analisis.py

Genera results/resultados.json (y arreglos .npy para las figuras).
"""
from __future__ import annotations

import csv
import json
import timeit
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from algebra import (determinante_exacto, gauss_jordan_exacto, inversa_exacta,
                     nulidad, rango, resolver_gauss_jordan)

RAIZ = Path(__file__).resolve().parents[1]
DATOS, RESULTADOS = RAIZ / "data", RAIZ / "results"
SEMILLA = 2026
RUTAS = ["Pequeños", "Medianos", "Grandes"]
RECURSOS = ["Banda de inducción", "Estación de clasificación", "Robot de carga"]


# --------------------------------------------------------------------- datos
def leer_csv(nombre):
    with open(DATOS / nombre, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cargar_datos():
    filas = leer_csv("matriz_A.csv")
    A = np.array([[float(f[k]) for k in list(f)[1:]] for f in filas])
    cap = leer_csv("capacidad.csv")
    c = np.array([float(f["capacidad_min_h"]) for f in cap])
    meta = np.array([float(f["meta_utilizacion"]) for f in cap])
    extra = leer_csv("recurso_extra.csv")[0]
    fila4 = np.array([float(extra[k]) for k in
                      ("ruta1_pequenos", "ruta2_medianos", "ruta3_grandes")])
    c4 = float(extra["capacidad_min_h"])
    meta4 = float(extra["meta_utilizacion"])
    return A, c, meta, fila4, c4, meta4


# ------------------------------------------------------------------ métricas
def numero_condicion(A):
    s = np.linalg.svd(A, compute_uv=False)
    return float(s[0] / s[-1]), s


def factibilidad(A, x, c):
    carga = A @ x
    return {
        "x_no_negativo": bool(np.all(x >= -1e-9)),
        "carga_min_h": carga.tolist(),
        "holgura_min_h": (c - carga).tolist(),
        "utilizacion": (carga / c).tolist(),
        "respeta_capacidad": bool(np.all(carga <= c + 1e-9)),
    }


def tiempo_medio(func, repeticiones=2000):
    t = timeit.repeat(func, number=repeticiones, repeat=5)
    return min(t) / repeticiones  # segundos por llamada


# ----------------------------------------------------------- simulaciones
def simular_operacion(A, x, n_horas=10_000, cv=0.30, semilla=SEMILLA):
    """Simula horas de operación con llegadas Poisson y tiempos Gamma.

    En cada hora, la ruta j recibe N_j ~ Poisson(x_j) paquetes y cada paquete
    usa el recurso i un tiempo T ~ Gamma con media a_ij y coeficiente de
    variación cv. Devuelve la matriz (n_horas x m) de minutos usados.
    """
    rng = np.random.default_rng(semilla)
    k = 1.0 / cv**2                     # forma de cada tiempo individual
    N = rng.poisson(x, size=(n_horas, len(x)))
    carga = np.zeros((n_horas, A.shape[0]))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            theta = A[i, j] * cv**2     # escala: media = k*theta = a_ij
            forma = N[:, j] * k         # suma de N gammas iid
            carga[:, i] += np.where(N[:, j] > 0,
                                    rng.gamma(np.maximum(forma, 1e-12), theta), 0.0)
    return carga, N


def sensibilidad_A(A, b, delta=0.10, n=5000, semilla=SEMILLA):
    """Perturba cada a_ij en ±delta (uniforme) y resuelve de nuevo."""
    rng = np.random.default_rng(semilla + 1)
    x0 = np.linalg.solve(A, b)
    X = np.empty((n, A.shape[1]))
    rel_A = np.empty(n)
    for t in range(n):
        E = rng.uniform(-delta, delta, size=A.shape)
        Ap = A * (1 + E)
        X[t] = np.linalg.solve(Ap, b)
        rel_A[t] = np.linalg.norm(Ap - A, 2) / np.linalg.norm(A, 2)
    rel_x = np.linalg.norm(X - x0, axis=1) / np.linalg.norm(x0)
    return X, rel_x, rel_A


# ---------------------------------------------------------------- principal
def main():
    RESULTADOS.mkdir(exist_ok=True)
    A, c, meta, fila4, c4, meta4 = cargar_datos()
    b = meta * c
    Ab = np.hstack([A, b.reshape(-1, 1)])
    R = {}

    # 1. Estructura del sistema --------------------------------------------
    kappa, sig = numero_condicion(A)
    det_ex = determinante_exacto(A)
    R["sistema"] = {
        "A": A.tolist(), "b": b.tolist(), "c": c.tolist(),
        "rango_A": rango(A), "rango_Ab": rango(Ab), "nulidad_A": nulidad(A),
        "det_numpy": float(np.linalg.det(A)),
        "det_exacto": str(det_ex), "det_exacto_float": float(det_ex),
        "valores_singulares": sig.tolist(), "kappa2": kappa,
        "kappa1": float(np.linalg.cond(A, 1)),
    }

    # 2. Solución: Gauss-Jordan propio, NumPy (LAPACK) y exacta -------------
    x_gj = resolver_gauss_jordan(A, b)
    x_np = np.linalg.solve(A, b)
    Rex, pasos = gauss_jordan_exacto(Ab)
    x_ex = np.array([float(f[-1]) for f in Rex])
    r = A @ x_gj - b
    R["solucion"] = {
        "x_gauss_jordan": x_gj.tolist(), "x_numpy": x_np.tolist(),
        "x_exacto": [str(f[-1]) for f in Rex], "x_exacto_float": x_ex.tolist(),
        "total_paquetes_h": float(x_gj.sum()),
        "residual_vector": r.tolist(),
        "residual_norma2": float(np.linalg.norm(r)),
        "error_rel_gj_vs_exacto": float(np.linalg.norm(x_gj - x_ex) / np.linalg.norm(x_ex)),
        "error_rel_numpy_vs_exacto": float(np.linalg.norm(x_np - x_ex) / np.linalg.norm(x_ex)),
        "t_gauss_jordan_s": tiempo_medio(lambda: resolver_gauss_jordan(A, b)),
        "t_numpy_s": tiempo_medio(lambda: np.linalg.solve(A, b)),
        "pasos_exactos": [(d, [[str(v) for v in fila] for fila in M]) for d, M in pasos],
    }
    R["factibilidad_base"] = factibilidad(A, x_gj, c)

    # 3. Inversa: sensibilidad de x ante cambios en b ------------------------
    Ainv = np.linalg.inv(A)
    R["inversa"] = {
        "A_inv": Ainv.tolist(),
        "A_inv_exacta": [[str(v) for v in fila] for fila in inversa_exacta(A.tolist())],
        "verificacion_AAinv_menos_I": float(np.linalg.norm(A @ Ainv - np.eye(3))),
    }

    # 4. Escenario de temporada alta: T(d) = A d -----------------------------
    crecimiento = np.array([1.10, 1.15, 1.35])
    d = x_gj * crecimiento
    carga_d = A @ d
    util_d = carga_d / c
    lam = float(np.min(c / carga_d))
    lam85 = float(np.min(meta * c / carga_d))      # con la meta de 85 %
    R["temporada_alta"] = {
        "crecimiento": crecimiento.tolist(), "demanda": d.tolist(),
        "total_demanda": float(d.sum()),
        "carga": carga_d.tolist(), "utilizacion": util_d.tolist(),
        "cuello_botella": RECURSOS[int(np.argmax(util_d))],
        "lambda_max": lam, "paquetes_max_mezcla": float(lam * d.sum()),
        "lambda_85": lam85, "paquetes_85_mezcla": float(lam85 * d.sum()),
        "faltante_min_h": (carga_d - c).tolist(),
        "capacidad_requerida_85": (carga_d / meta).tolist(),
        "minutos_extra_para_85": (carga_d / meta - c).tolist(),
    }

    # 5. Escenario de mantenimiento del robot (disponibilidad 60 %) ----------
    c_m = c.copy(); c_m[2] = 0.60 * 60
    b_m = meta * c_m
    x_m = resolver_gauss_jordan(A, b_m)
    lam_m = float(np.min(c_m / (A @ x_gj)))        # al 100 % del recurso limitante
    lam_m85 = float(np.min(meta * c_m / (A @ x_gj)))  # a la meta de 85 %
    R["mantenimiento_robot"] = {
        "c": c_m.tolist(), "b": b_m.tolist(),
        "x": x_m.tolist(), **factibilidad(A, x_m, c_m),
        "lambda_mezcla_base": lam_m,
        "total_mezcla_base": float(lam_m * x_gj.sum()),
        "lambda_85": lam_m85, "total_85": float(lam_m85 * x_gj.sum()),
    }

    # 6. Sistema sobredeterminado (4 recursos): mínimos cuadrados ------------
    A4 = np.vstack([A, fila4]); c4v = np.append(c, c4); b4 = np.append(b, meta4 * c4)
    A4b = np.hstack([A4, b4.reshape(-1, 1)])
    AtA = A4.T @ A4
    x_ne = resolver_gauss_jordan(AtA, A4.T @ b4)        # ecuaciones normales
    x_ls, *_ = np.linalg.lstsq(A4, b4, rcond=None)      # SVD (LAPACK)
    r4 = A4 @ x_ls - b4
    k4, s4 = numero_condicion(A4)
    autoval = np.linalg.eigvalsh(AtA)
    R["sobredeterminado"] = {
        "A4": A4.tolist(), "b4": b4.tolist(), "c4": c4v.tolist(),
        "rango_A4": rango(A4), "rango_A4b": rango(A4b), "nulidad_A4": nulidad(A4),
        "x_ecuaciones_normales": x_ne.tolist(), "x_lstsq": x_ls.tolist(),
        "dif_rel_metodos": float(np.linalg.norm(x_ne - x_ls) / np.linalg.norm(x_ls)),
        "residual_vector": r4.tolist(), "residual_norma2": float(np.linalg.norm(r4)),
        "valores_singulares": s4.tolist(), "kappa2_A4": k4,
        "kappa2_AtA": float(np.linalg.cond(AtA)),
        "autovalores_AtA": autoval.tolist(),
        "sigma_cuadrada": (s4 ** 2)[::-1].tolist(),
        "AtA_simetrica": bool(np.allclose(AtA, AtA.T)),
        "AtA_definida_positiva": bool(np.all(autoval > 0)),
        "ortogonalidad_At_residual": float(np.linalg.norm(A4.T @ r4)),
        **factibilidad(A4, x_ls, c4v),
    }

    # 7. Validación con datos simulados (Monte Carlo) ------------------------
    carga_sim, N = simular_operacion(A, x_gj)
    R["montecarlo"] = {
        "n_horas": int(carga_sim.shape[0]), "cv_tiempos": 0.30,
        "paquetes_medios": N.mean(axis=0).tolist(),
        "carga_media": carga_sim.mean(axis=0).tolist(),
        "carga_desv": carga_sim.std(axis=0, ddof=1).tolist(),
        "carga_p95": np.percentile(carga_sim, 95, axis=0).tolist(),
        "error_rel_media_vs_b_pct": (100 * (carga_sim.mean(axis=0) - b) / b).tolist(),
        "prob_supera_meta": (carga_sim > b).mean(axis=0).tolist(),
        "prob_supera_capacidad": (carga_sim > c).mean(axis=0).tolist(),
        "prob_alguno_supera_capacidad": float((carga_sim > c).any(axis=1).mean()),
    }
    np.save(RESULTADOS / "carga_simulada.npy", carga_sim)
    extra = {}
    for nombre, (xx, cv) in {"base_cv1": (x_gj, 1.0), "alta_cv03": (d, 0.30)}.items():
        cs, _ = simular_operacion(A, xx, cv=cv)
        extra[nombre] = {"carga_media": cs.mean(axis=0).tolist(),
                         "carga_desv": cs.std(axis=0, ddof=1).tolist(),
                         "prob_supera_capacidad": (cs > c).mean(axis=0).tolist(),
                         "prob_alguno_supera_capacidad": float((cs > c).any(axis=1).mean())}
        if nombre == "alta_cv03":
            np.save(RESULTADOS / "carga_simulada_alta.npy", cs)
    R["montecarlo_extra"] = extra

    # 8. Sensibilidad ante errores en los tiempos a_ij (±10 %) ---------------
    X, rel_x, rel_A = sensibilidad_A(A, b)
    R["sensibilidad_A"] = {
        "delta": 0.10, "n": int(X.shape[0]),
        "x_p5": np.percentile(X, 5, axis=0).tolist(),
        "x_p50": np.percentile(X, 50, axis=0).tolist(),
        "x_p95": np.percentile(X, 95, axis=0).tolist(),
        "prop_alguna_negativa": float((X < 0).any(axis=1).mean()),
        "rel_x_mediana": float(np.median(rel_x)), "rel_x_p95": float(np.percentile(rel_x, 95)),
        "rel_A_mediana": float(np.median(rel_A)),
        "amplificacion_mediana": float(np.median(rel_x / rel_A)),
        "amplificacion_max": float(np.max(rel_x / rel_A)),
    }
    np.save(RESULTADOS / "x_perturbadas.npy", X)
    tabla = []
    for delta in (0.02, 0.05, 0.10):
        Xd, rx, ra = sensibilidad_A(A, b, delta=delta)
        np.save(RESULTADOS / f"x_perturbadas_{int(delta*100):02d}.npy", Xd)
        tabla.append({"delta": delta,
                      "rel_A_mediana": float(np.median(ra)),
                      "rel_x_mediana": float(np.median(rx)),
                      "rel_x_p95": float(np.percentile(rx, 95)),
                      "prop_alguna_negativa": float((Xd < 0).any(axis=1).mean()),
                      "prop_amplificacion_menor_kappa": float((rx / ra <= kappa).mean())})
    R["sensibilidad_A"]["por_delta"] = tabla

    # 9. Línea base de optimización (programación lineal) --------------------
    lp = linprog(-np.ones(3), A_ub=A, b_ub=c, bounds=[(0, None)] * 3, method="highs")
    lp_mix = linprog(-np.ones(1), A_ub=(A @ x_gj).reshape(-1, 1), b_ub=c,
                     bounds=[(0, None)], method="highs")
    R["programacion_lineal"] = {
        "x_max_total": lp.x.tolist(), "total": float(-lp.fun),
        "lambda_mezcla_fija": float(lp_mix.x[0]),
        "total_mezcla_fija": float(lp_mix.x[0] * x_gj.sum()),
    }

    with open(RESULTADOS / "resultados.json", "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    return R


if __name__ == "__main__":
    res = main()
    s = res["solucion"]
    print("x* (paquetes/h):", np.round(s["x_gauss_jordan"], 3))
    print("x* exacto:", s["x_exacto"])
    print("residual ||Ax-b||2 =", s["residual_norma2"])
    print("kappa2(A) =", res["sistema"]["kappa2"])
    print("rango(A) =", res["sistema"]["rango_A"], " rango([A|b]) =", res["sistema"]["rango_Ab"],
          " nulidad(A) =", res["sistema"]["nulidad_A"])
    print("Cuello de botella en temporada alta:", res["temporada_alta"]["cuello_botella"])
