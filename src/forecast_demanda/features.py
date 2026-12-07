"""Variables de calendario y rezagos para pronosticar una semana completa.

Regla para evitar fugas de información: se pronostica toda la semana W de una
vez, con lo que se sabe el domingo anterior. Por eso todos los rezagos miran
al menos 7 días (168 horas) hacia atrás, y los niveles se calculan con
semanas que ya terminaron.
"""

import numpy as np
import pandas as pd

from forecast_demanda import fechas_especiales

HORAS_SEMANA = 168

FEATURES = [
    "hora",
    "dia_semana",
    "semana_anio",
    "mes",
    "dias_a_navidad",
    "feriado_cerca",
    "lag_1sem",
    "lag_2sem",
    "prom_4sem",
    "nivel_semana_anterior",
    "nivel_4sem",
]


def columnas_modelo(config: dict) -> list[str]:
    """Variables que usa el modelo según la configuración del comercio.

    Sin fechas especiales activas queda el modelo original, que solo marcaba
    los días junto a un cierre (`feriado_cerca`). Con ellas, esa variable se
    reemplaza por feriado, víspera y día posterior, más las fechas comerciales.
    """
    activas = fechas_especiales.variables_activas(
        config.get("fechas_especiales"), config["calendario"].get("pais_feriados")
    )
    if not activas:
        return list(FEATURES)
    return [c for c in FEATURES if c != "feriado_cerca"] + activas


def inicio_semana(fechas: pd.Series) -> pd.Series:
    """Lunes 00:00 de la semana de cada fecha."""
    dia = fechas.dt.normalize()
    return dia - pd.to_timedelta(dia.dt.day_of_week, unit="D")


def agregar_features(
    serie: pd.DataFrame,
    variable: str = "tickets",
    config_fechas: dict | None = None,
    pais: str | None = None,
    subdivision: str | None = None,
) -> pd.DataFrame:
    """Agrega la columna objetivo `y` y las variables del modelo.

    `serie` debe tener todas las horas seguidas de cada sucursal (también las
    cerradas), con las columnas que arma `datos.construir_serie`.
    Las horas cerradas no aportan rezagos: un feriado con 0 ventas no debe
    hacer creer al modelo que la semana siguiente habrá poca demanda.
    """
    datos = serie.sort_values(["sucursal", "fecha_hora"]).copy()
    datos["y"] = datos[variable].where(datos["abierto"])

    por_sucursal = datos.groupby("sucursal")["y"]
    for semanas in (1, 2, 3, 4):
        datos[f"lag_{semanas}sem"] = por_sucursal.shift(HORAS_SEMANA * semanas)
    datos["prom_4sem"] = datos[["lag_1sem", "lag_2sem", "lag_3sem", "lag_4sem"]].mean(axis=1)

    # Nivel general de las semanas previas (promedio por hora abierta).
    datos["semana"] = inicio_semana(datos["fecha_hora"])
    nivel = datos.groupby(["sucursal", "semana"])["y"].mean().rename("nivel").reset_index()
    nivel = nivel.sort_values(["sucursal", "semana"])
    por_semana = nivel.groupby("sucursal")["nivel"]
    nivel["nivel_semana_anterior"] = por_semana.shift(1)
    nivel["nivel_4sem"] = por_semana.transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())
    datos = datos.merge(
        nivel[["sucursal", "semana", "nivel_semana_anterior", "nivel_4sem"]],
        on=["sucursal", "semana"],
        how="left",
    )

    # Calendario.
    datos["semana_anio"] = datos["fecha_hora"].dt.isocalendar().week.astype(int)
    datos["mes"] = datos["fecha_hora"].dt.month
    navidad = pd.to_datetime(datos["fecha_hora"].dt.year.astype(str) + "-12-25")
    dias = (navidad - datos["fecha"]).dt.days
    # Después del 25 de diciembre se cuenta hacia la Navidad siguiente, y más
    # allá de 90 días la distancia deja de importar.
    datos["dias_a_navidad"] = np.clip(np.where(dias < 0, dias + 365, dias), 0, 90)
    feriados = set(datos.loc[datos["cerrado"], "fecha"])
    datos["feriado_cerca"] = (
        (datos["fecha"] - pd.Timedelta(days=1)).isin(feriados)
        | (datos["fecha"] + pd.Timedelta(days=1)).isin(feriados)
    ).astype(int)
    return fechas_especiales.marcar(datos, config_fechas, pais, subdivision)


def filas_modelables(datos: pd.DataFrame) -> pd.Series:
    """Horas abiertas con al menos algo de historia para los rezagos."""
    return datos["abierto"] & datos["prom_4sem"].notna() & datos["nivel_4sem"].notna()
