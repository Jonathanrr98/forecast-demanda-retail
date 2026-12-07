"""Baselines y modelo principal (gradient boosting con regresión por cuantiles).

Todos los métodos devuelven un DataFrame con las columnas `p50` y `p80`
(o los cuantiles configurados), para poder compararlos y usarlos igual.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from forecast_demanda.features import FEATURES


def _columna(cuantil: float) -> str:
    return f"p{round(cuantil * 100)}"


# --- Baselines -------------------------------------------------------------


def pronostico_naive_estacional(datos: pd.DataFrame) -> pd.Series:
    """La misma hora de la semana anterior.

    Si esa hora estuvo cerrada (por ejemplo, un feriado), se usa la de hace
    dos semanas; si tampoco hay dato, el promedio de las últimas cuatro.
    """
    return datos["lag_1sem"].fillna(datos["lag_2sem"]).fillna(datos["prom_4sem"])


def pronostico_promedio_4sem(datos: pd.DataFrame) -> pd.Series:
    """Promedio de la misma hora y día en las últimas cuatro semanas."""
    return datos["prom_4sem"]


BASELINES = {
    "naive_estacional": pronostico_naive_estacional,
    "promedio_4sem": pronostico_promedio_4sem,
}


class Baseline:
    """Baseline con margen: el punto es la regla simple, y los cuantiles
    superiores se obtienen sumando el error típico que tuvo esa regla en las
    semanas de entrenamiento (sin mirar el futuro).
    """

    def __init__(self, nombre: str, cuantiles: list[float], semanas_margen: int = 8):
        self.nombre = nombre
        self.regla = BASELINES[nombre]
        self.cuantiles = cuantiles
        self.semanas_margen = semanas_margen
        self.margenes: dict[float, float] = {}

    def fit(self, entrenamiento: pd.DataFrame) -> "Baseline":
        recientes = entrenamiento[
            entrenamiento["fecha_hora"]
            >= entrenamiento["fecha_hora"].max() - pd.Timedelta(weeks=self.semanas_margen)
        ]
        residuos = recientes["y"] - self.regla(recientes)
        punto = 0.5
        for q in self.cuantiles:
            # El P50 es la propia regla; los demás cuantiles corren la regla
            # según los residuos, sin bajar nunca del punto.
            margen = residuos.quantile(q) - residuos.quantile(punto)
            self.margenes[q] = max(float(margen), 0.0) if q > punto else 0.0
        return self

    def predict(self, datos: pd.DataFrame) -> pd.DataFrame:
        punto = self.regla(datos).clip(lower=0)
        return pd.DataFrame(
            {_columna(q): punto + self.margenes[q] for q in self.cuantiles}, index=datos.index
        )


# --- Modelo principal ------------------------------------------------------


class ModeloCuantiles:
    """Un HistGradientBoostingRegressor por cuantil (P50 y P80 por defecto).

    Se eligió el de scikit-learn en lugar de LightGBM: tiene pérdida por
    cuantiles, maneja valores faltantes en los rezagos y no suma dependencias.
    """

    nombre = "gradient_boosting"

    def __init__(self, cuantiles: list[float], semilla: int = 42, columnas: list[str] | None = None):
        self.cuantiles = cuantiles
        self.semilla = semilla
        self.columnas = list(columnas or FEATURES)
        self.modelos: dict[float, HistGradientBoostingRegressor] = {}

    def _nuevo(self, cuantil: float) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=cuantil,
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=self.semilla,
        )

    def fit(self, entrenamiento: pd.DataFrame) -> "ModeloCuantiles":
        X, y = entrenamiento[self.columnas], entrenamiento["y"]
        for q in self.cuantiles:
            self.modelos[q] = self._nuevo(q).fit(X, y)
        return self

    def predict(self, datos: pd.DataFrame) -> pd.DataFrame:
        X = datos[getattr(self, "columnas", FEATURES)]
        salida = pd.DataFrame(index=datos.index)
        for q in sorted(self.cuantiles):
            salida[_columna(q)] = np.clip(self.modelos[q].predict(X), 0, None)
        # Los cuantiles se entrenan por separado: se fuerza que no se crucen.
        columnas = [_columna(q) for q in sorted(self.cuantiles)]
        salida[columnas] = np.maximum.accumulate(salida[columnas].to_numpy(), axis=1)
        return salida


METODOS = ["naive_estacional", "promedio_4sem", "gradient_boosting"]


def crear_metodo(nombre: str, cuantiles: list[float], semilla: int = 42, columnas: list[str] | None = None):
    """Crea un método de pronóstico por nombre. `columnas` son las variables del modelo."""
    if nombre == "gradient_boosting":
        return ModeloCuantiles(cuantiles, semilla, columnas)
    return Baseline(nombre, cuantiles)
