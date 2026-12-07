"""Backtesting con origen móvil y métricas."""

import numpy as np
import pandas as pd

from forecast_demanda.features import filas_modelables
from forecast_demanda.modelos import METODOS, crear_metodo


def mae(real: pd.Series, pronostico: pd.Series) -> float:
    """Error absoluto medio, en pedidos por hora."""
    return float(np.mean(np.abs(real - pronostico)))


def wape(real: pd.Series, pronostico: pd.Series) -> float:
    """Error absoluto total dividido por la demanda total.

    A diferencia del MAPE, no explota en las horas con 0 pedidos.
    """
    return float(np.sum(np.abs(real - pronostico)) / np.sum(real))


def cobertura(real: pd.Series, cuantil_superior: pd.Series) -> float:
    """Proporción de horas en que la demanda real no superó el cuantil.

    Un P80 bien calibrado debería cubrir cerca del 80 % de las horas.
    """
    return float(np.mean(real <= cuantil_superior))


def semanas_prueba(datos: pd.DataFrame, cantidad: int) -> list[pd.Timestamp]:
    """Los lunes de las últimas `cantidad` semanas completas de la serie.

    Una semana está completa si los datos llegan hasta su último día de
    atención: el domingo, o el viernes en un comercio que cierra los fines de
    semana. La serie termina en la última hora con ventas, que puede ser antes
    del cierre de ese día.
    """
    ultimo_dia = datos["fecha_hora"].max().normalize()
    if "en_horario" in datos.columns and datos["en_horario"].any():
        ultimo_dia_abierto = int(datos.loc[datos["en_horario"], "fecha_hora"].dt.day_of_week.max())
    else:
        ultimo_dia_abierto = 6
    semanas = sorted(datos["semana"].unique())
    completas = [s for s in semanas if s + pd.Timedelta(days=ultimo_dia_abierto) <= ultimo_dia]
    return [pd.Timestamp(s) for s in completas[-cantidad:]]


def backtest(
    datos: pd.DataFrame, config_modelo: dict, metodos: list[str] = METODOS, columnas: list[str] | None = None
) -> pd.DataFrame:
    """Simula el uso real: cada domingo se entrena con el pasado y se pronostica
    la semana siguiente completa. Se repite para cada semana de prueba.

    Devuelve una fila por hora abierta de las semanas de prueba, con la demanda
    real y los cuantiles de cada método (columnas `<metodo>_p50`, ...).
    """
    cuantiles = config_modelo["cuantiles"]
    modelables = datos[filas_modelables(datos)]
    resultados = []
    for semana in semanas_prueba(datos, config_modelo["semanas_prueba"]):
        entrenamiento = modelables[modelables["fecha_hora"] < semana]
        prueba = modelables[modelables["semana"] == semana]
        if prueba.empty:
            continue
        salida = prueba[["sucursal", "fecha_hora", "semana", "fecha", "hora", "dia_semana", "y"]].copy()
        salida = salida.rename(columns={"y": "real"})
        for nombre in metodos:
            metodo = crear_metodo(nombre, cuantiles, config_modelo["semilla"], columnas).fit(entrenamiento)
            predicho = metodo.predict(prueba)
            for columna in predicho.columns:
                salida[f"{nombre}_{columna}"] = predicho[columna]
        resultados.append(salida)
    return pd.concat(resultados, ignore_index=True)


def tabla_metricas(resultados: pd.DataFrame, metodos: list[str] = METODOS) -> pd.DataFrame:
    """MAE y WAPE del P50, y cobertura de cada cuantil superior (P80, P90...), por método."""
    filas = []
    for nombre in metodos:
        punto = resultados[f"{nombre}_p50"]
        fila = {"metodo": nombre, "MAE": mae(resultados["real"], punto), "WAPE": wape(resultados["real"], punto)}
        for columna in sorted(c for c in resultados.columns if c.startswith(f"{nombre}_p") and c[len(nombre) + 2:].isdigit()):
            sufijo = columna[len(nombre) + 1:]
            if sufijo != "p50":
                fila[f"cobertura_{sufijo.upper()}"] = cobertura(resultados["real"], resultados[columna])
        filas.append(fila)
    return pd.DataFrame(filas).set_index("metodo")


def elegir_metodo(metricas: pd.DataFrame) -> str:
    """El método con menor WAPE. Si el modelo no le gana a un baseline, gana el baseline."""
    return str(metricas["WAPE"].idxmin())


def wape_por_semana(resultados: pd.DataFrame, metodos: list[str] = METODOS) -> pd.DataFrame:
    """WAPE de cada método en cada semana de prueba."""
    return resultados.groupby("semana").apply(
        lambda g: pd.Series({m: wape(g["real"], g[f"{m}_p50"]) for m in metodos}),
        include_groups=False,
    )


def semana_mediana(resultados: pd.DataFrame, metodo: str) -> pd.Timestamp:
    """La semana con el error mediano del método: ni la mejor ni la peor."""
    errores = wape_por_semana(resultados, [metodo])[metodo].sort_values()
    return pd.Timestamp(errores.index[len(errores) // 2])
