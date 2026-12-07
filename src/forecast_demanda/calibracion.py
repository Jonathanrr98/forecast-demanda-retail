"""Calibración de los cuantiles superiores (P80, P90) con los errores pasados.

Problema: en el backtesting, el P80 del modelo cubrió cerca del 75 % de las
horas en lugar del 80 %. Es decir, el margen era un poco corto.

Solución (ajuste conformal simple): se mira cuánto se quedó corto el cuantil
en semanas ya conocidas y se le suma lo necesario para que, en esas semanas,
hubiera cubierto la proporción prometida. El ajuste se escala con la raíz del
pronóstico P50, porque en las horas con más clientes el error absoluto es más
grande (como en una distribución de Poisson).

Para que la medición sea honesta, cada semana de prueba se calibra solo con
las semanas de prueba anteriores, nunca con ella misma.
"""

import math

import numpy as np
import pandas as pd


def _escala(p50) -> np.ndarray:
    return np.sqrt(np.clip(np.asarray(p50, dtype=float), 1.0, None))


def ajuste(real, predicho, p50, cuantil: float) -> float:
    """Cuánto sumar al cuantil (en unidades de la escala) para cubrir lo prometido.

    Usa el cuantil empírico de los errores normalizados, con la corrección de
    muestra finita habitual de los métodos conformales: ceil((n + 1) q) / n.
    """
    errores = (np.asarray(real, dtype=float) - np.asarray(predicho, dtype=float)) / _escala(p50)
    n = len(errores)
    if n == 0:
        return 0.0
    nivel = min(1.0, math.ceil((n + 1) * cuantil) / n)
    return float(np.quantile(errores, nivel, method="higher"))


def aplicar(predicho, p50, delta: float) -> np.ndarray:
    """Cuantil calibrado: nunca por debajo del P50 ni de cero."""
    calibrado = np.asarray(predicho, dtype=float) + delta * _escala(p50)
    return np.maximum(np.maximum(calibrado, np.asarray(p50, dtype=float)), 0.0)


def calibrar_backtest(
    backtest: pd.DataFrame, metodos: list[str], cuantiles: list[float], semanas_minimas: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibra los cuantiles superiores de cada semana de prueba con las anteriores.

    Devuelve:
    - el backtest con las columnas `<metodo>_p80`, ... ya calibradas (las
      originales quedan en `<metodo>_p80_sin_calibrar`);
    - una tabla con la cobertura antes y después, medida solo en las semanas
      que tuvieron al menos `semanas_minimas` semanas anteriores para calibrar.
    Las primeras semanas quedan sin calibrar: no hay con qué hacerlo.
    """
    salida = backtest.copy()
    superiores = [q for q in sorted(cuantiles) if q > 0.5]
    filas = []
    for sucursal, del_local in backtest.groupby("sucursal"):
        semanas = sorted(del_local["semana"].unique())
        for metodo in metodos:
            p50 = f"{metodo}_p50"
            for q in superiores:
                columna = f"{metodo}_p{round(q * 100)}"
                salida.loc[del_local.index, f"{columna}_sin_calibrar"] = del_local[columna]
                medibles = []
                for i, semana in enumerate(semanas):
                    if i < semanas_minimas:
                        continue
                    previas = del_local[del_local["semana"] < semana]
                    delta = ajuste(previas["real"], previas[columna], previas[p50], q)
                    filas_semana = del_local.index[del_local["semana"] == semana]
                    actual = del_local.loc[filas_semana]
                    salida.loc[filas_semana, columna] = aplicar(actual[columna], actual[p50], delta)
                    medibles.extend(filas_semana)
                if medibles:
                    real = backtest.loc[medibles, "real"]
                    filas.append(
                        {
                            "sucursal": sucursal,
                            "metodo": metodo,
                            "cuantil": q,
                            "semanas_medidas": len(semanas) - semanas_minimas,
                            "cobertura_antes": float(np.mean(real <= backtest.loc[medibles, columna])),
                            "cobertura_despues": float(np.mean(real <= salida.loc[medibles, columna])),
                        }
                    )
    # Los cuantiles calibrados no deben cruzarse: el P90 nunca por debajo del P80.
    for metodo in metodos:
        anterior = salida[f"{metodo}_p50"]
        for q in superiores:
            columna = f"{metodo}_p{round(q * 100)}"
            salida[columna] = np.maximum(salida[columna], anterior)
            anterior = salida[columna]
    return salida, pd.DataFrame(filas)


def ajustes_finales(backtest: pd.DataFrame, metodo: str, cuantiles: list[float]) -> dict[float, float]:
    """Ajuste de cada cuantil superior con todas las semanas de prueba, para el pronóstico real."""
    columna = lambda q: f"{metodo}_p{round(q * 100)}"  # noqa: E731
    sin_calibrar = lambda q: f"{columna(q)}_sin_calibrar"  # noqa: E731
    return {
        q: ajuste(
            backtest["real"],
            backtest[sin_calibrar(q)] if sin_calibrar(q) in backtest else backtest[columna(q)],
            backtest[f"{metodo}_p50"],
            q,
        )
        for q in sorted(cuantiles)
        if q > 0.5
    }


def aplicar_al_pronostico(pronostico: pd.DataFrame, ajustes: dict[float, float]) -> pd.DataFrame:
    """Aplica los ajustes a un pronóstico con columnas p50, p80, p90..."""
    salida = pronostico.copy()
    anterior = salida["p50"]
    for q, delta in sorted(ajustes.items()):
        columna = f"p{round(q * 100)}"
        salida[columna] = np.maximum(aplicar(salida[columna], salida["p50"], delta), anterior)
        anterior = salida[columna]
    return salida
