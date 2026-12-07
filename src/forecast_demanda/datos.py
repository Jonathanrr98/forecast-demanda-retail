"""De transacciones a una serie de demanda por hora."""

import pandas as pd

from forecast_demanda import calendario


def agregar_por_hora(transacciones: pd.DataFrame) -> pd.DataFrame:
    """Cuenta tickets únicos y suma unidades por sucursal y hora.

    Un ticket con varias líneas se cuenta una sola vez, en la hora de su
    primera línea.
    """
    datos = transacciones.copy()
    datos["fecha_hora"] = datos["fecha_hora"].dt.floor("h")
    por_ticket = datos.groupby(["sucursal", "ticket_id"]).agg(
        fecha_hora=("fecha_hora", "min"), unidades=("unidades", "sum")
    )
    agregado = (
        por_ticket.groupby(["sucursal", "fecha_hora"])
        .agg(tickets=("unidades", "size"), unidades=("unidades", "sum"))
        .reset_index()
    )
    return agregado


def obtener_horario(agregado: pd.DataFrame, config_calendario: dict) -> dict[int, list[int]]:
    """Horario de una sucursal: el de la configuración o el detectado en los datos."""
    if config_calendario["horario"] == "auto":
        return calendario.detectar_horario(
            agregado,
            umbral_horario=config_calendario["umbral_horario"],
            umbral_dia=config_calendario["umbral_dia_abierto"],
        )
    return calendario.horario_desde_config(config_calendario["horario"])


def construir_serie(agregado: pd.DataFrame, config_calendario: dict) -> tuple[pd.DataFrame, dict]:
    """Arma la serie horaria completa de cada sucursal.

    - Incluye todas las horas del período (también las de cierre), con 0 donde
      no hubo ventas, para que los rezagos se puedan buscar por fecha.
    - `abierto` marca las horas que se modelan: dentro del horario y en un día
      que no estuvo cerrado.
    - Un día de apertura habitual sin ninguna venta se considera cerrado
      (por ejemplo, el cierre de fin de año). Si no, el modelo aprendería
      demanda 0 donde en realidad el comercio no abrió.

    Devuelve la serie y un diccionario {sucursal: horario}.
    """
    series = []
    horarios = {}
    for sucursal, del_local in agregado.groupby("sucursal"):
        horario = obtener_horario(del_local, config_calendario)
        horarios[sucursal] = horario

        inicio = del_local["fecha_hora"].min().normalize()
        # La serie termina en la última hora con ventas: si el archivo se cortó
        # a mitad de un día, las horas siguientes no son "cero ventas".
        fin = del_local["fecha_hora"].max()
        grilla = pd.DataFrame({"fecha_hora": pd.date_range(inicio, fin, freq="h")})
        grilla["sucursal"] = sucursal
        grilla = grilla.merge(del_local, on=["sucursal", "fecha_hora"], how="left")
        grilla[["tickets", "unidades"]] = grilla[["tickets", "unidades"]].fillna(0)

        anios = list(range(inicio.year, fin.year + 2))
        fechas_feriado = calendario.feriados(
            config_calendario.get("pais_feriados"), anios, config_calendario.get("subdivision_feriados")
        )
        grilla = calendario.marcar_calendario(
            grilla,
            horario,
            fechas_feriado,
            config_calendario.get("dias_cerrados"),
            config_calendario.get("cierra_en_feriados", True),
        )

        ventas_dia = grilla[grilla["en_horario"]].groupby("fecha")["tickets"].sum()
        dias_sin_ventas = set(ventas_dia[ventas_dia == 0].index)
        grilla["sin_ventas"] = grilla["fecha"].isin(dias_sin_ventas)
        grilla["cerrado"] = grilla["cerrado"] | grilla["sin_ventas"]
        grilla["abierto"] = grilla["en_horario"] & ~grilla["cerrado"]
        series.append(grilla)

    serie = pd.concat(series, ignore_index=True)
    return serie, horarios


def resumen_horario(horario: dict[int, list[int]]) -> pd.DataFrame:
    """Tabla legible del horario: apertura y cierre por día."""
    filas = []
    for dia, horas in horario.items():
        if horas:
            filas.append({"dia": calendario.DIAS[dia], "abre": min(horas), "cierra": max(horas) + 1})
        else:
            filas.append({"dia": calendario.DIAS[dia], "abre": None, "cierra": None})
    return pd.DataFrame(filas)
