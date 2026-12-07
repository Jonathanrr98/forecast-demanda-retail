"""Horario de atención, feriados y días cerrados."""

import holidays
import pandas as pd

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]


def detectar_horario(
    agregado: pd.DataFrame, umbral_horario: float = 0.5, umbral_dia: float = 0.5
) -> dict[int, list[int]]:
    """Deduce el horario de atención de una sucursal a partir de sus ventas.

    - Un día de la semana es de apertura si tuvo ventas en al menos
      `umbral_dia` de las semanas del período.
    - Dentro de ese día, una hora entra al horario si tuvo ventas en al menos
      `umbral_horario` de los días con ventas.

    `agregado` tiene una fila por hora con ventas (columnas fecha_hora y tickets).
    Devuelve {día de la semana (0 = lunes): [horas de inicio de cada franja]}.
    """
    con_ventas = agregado[agregado["tickets"] > 0]
    fechas = con_ventas["fecha_hora"].dt.normalize()
    horas = con_ventas["fecha_hora"].dt.hour
    dia_semana = fechas.dt.day_of_week

    semanas = (fechas.max() - fechas.min()).days / 7
    dias_con_ventas = fechas.groupby(dia_semana).nunique()

    horario = {}
    for dia in range(7):
        n_dias = dias_con_ventas.get(dia, 0)
        if n_dias < umbral_dia * semanas:
            horario[dia] = []
            continue
        del_dia = dia_semana == dia
        dias_por_hora = fechas[del_dia].groupby(horas[del_dia]).nunique()
        horario[dia] = sorted(int(h) for h, n in dias_por_hora.items() if n >= umbral_horario * n_dias)
    return horario


def horario_desde_config(horario_config: dict) -> dict[int, list[int]]:
    """Convierte {"lunes": [8, 18], ...} en {0: [8, 9, ..., 17], ...}.

    [8, 18] significa que abre a las 8 y cierra a las 18: la última franja
    atendida es la de 17 a 18. Los días que no aparecen quedan cerrados.
    """
    horario = {dia: [] for dia in range(7)}
    for nombre, (apertura, cierre) in horario_config.items():
        horario[DIAS.index(nombre.lower())] = list(range(int(apertura), int(cierre)))
    return horario


def feriados(pais: str | None, anios: list[int], subdivision: str | None = None) -> set[pd.Timestamp]:
    """Feriados del país indicado (código ISO, por ejemplo GB o UY).

    `subdivision` agrega los feriados regionales (por ejemplo SCT para Escocia).
    """
    if not pais:
        return set()
    return {
        pd.Timestamp(fecha) for fecha in holidays.country_holidays(pais, subdiv=subdivision, years=anios)
    }


def marcar_calendario(
    grilla: pd.DataFrame,
    horario: dict[int, list[int]],
    fechas_feriado: set[pd.Timestamp],
    dias_cerrados: list[str] | None = None,
    cierra_en_feriados: bool = True,
) -> pd.DataFrame:
    """Agrega columnas de calendario a una grilla con una fila por hora.

    - en_horario: la hora está dentro del horario habitual de ese día.
    - feriado: el día es feriado.
    - cerrado: día cerrado indicado en la configuración, o feriado si el
      comercio no abre en feriados (`cierra_en_feriados`).
    """
    datos = grilla.copy()
    fecha = datos["fecha_hora"].dt.normalize()
    datos["fecha"] = fecha
    datos["hora"] = datos["fecha_hora"].dt.hour
    datos["dia_semana"] = datos["fecha_hora"].dt.day_of_week

    pares_abiertos = {(dia, hora) for dia, horas in horario.items() for hora in horas}
    datos["en_horario"] = [
        (d, h) in pares_abiertos for d, h in zip(datos["dia_semana"], datos["hora"])
    ]
    datos["feriado"] = fecha.isin(fechas_feriado)
    cerrados = {pd.Timestamp(d) for d in (dias_cerrados or [])}
    datos["cerrado"] = fecha.isin(cerrados)
    if cierra_en_feriados:
        datos["cerrado"] = datos["cerrado"] | datos["feriado"]
    return datos
