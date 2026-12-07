"""Feriados y fechas comerciales como variables del modelo.

Hay dos grupos de variables, todas valen 0 o 1 para cada hora:

- Feriados (de la librería `holidays` más los días cerrados de la
  configuración): el día es feriado, es víspera de feriado o es el día
  posterior.
- Fechas comerciales recurrentes: días de cobro, la semana previa a Navidad y
  a Reyes, la semana del Día de la Madre y del Padre, la semana previa al
  inicio de clases y los días de cobro del aguinaldo.

Las fechas comerciales cambian según el país. Por eso hay valores por defecto
para Uruguay (UY) y Reino Unido (GB), y cada una se puede cambiar en la
configuración (sección `fechas_especiales`).
"""

import pandas as pd
from dateutil.easter import easter

from forecast_demanda import calendario

VARIABLES_FERIADO = ["feriado", "vispera_feriado", "dia_despues_feriado"]
VARIABLES_COMERCIALES = [
    "dia_cobro",
    "previa_navidad",
    "previa_reyes",
    "semana_dia_madre",
    "semana_dia_padre",
    "previa_inicio_clases",
    "aguinaldo",
]

# Nombres para mostrar en la app y en las etiquetas del plan.
ETIQUETAS = {
    "feriado": "🎉 Feriado",
    "vispera_feriado": "📅 Víspera de feriado",
    "dia_despues_feriado": "📅 Después de feriado",
    "dia_cobro": "💵 Días de cobro",
    "previa_navidad": "🎄 Semana previa a Navidad",
    "previa_reyes": "👑 Previa de Reyes",
    "semana_dia_madre": "💐 Semana del Día de la Madre",
    "semana_dia_padre": "👔 Semana del Día del Padre",
    "previa_inicio_clases": "🎒 Previa al inicio de clases",
    "aguinaldo": "💰 Cobro del aguinaldo",
}

# Qué fechas comerciales se usan por país y cuándo caen. Las fechas "MM-DD"
# marcan el día de inicio aproximado; se pueden cambiar en la configuración.
POR_PAIS = {
    "UY": {
        "comerciales": VARIABLES_COMERCIALES,
        "dia_madre": ("domingo_n", 5, 2),  # segundo domingo de mayo
        "dia_padre": ("domingo_n", 7, 2),  # segundo domingo de julio
        "inicio_clases": "03-01",
        "aguinaldo": ["06-24", "12-14"],  # se cobra antes del 30/6 y del 20/12
    },
    "GB": {
        "comerciales": ["dia_cobro", "previa_navidad", "semana_dia_madre", "semana_dia_padre", "previa_inicio_clases"],
        "dia_madre": ("pascua", -21),  # Mothering Sunday: tres semanas antes de Pascua
        "dia_padre": ("domingo_n", 6, 3),  # tercer domingo de junio
        "inicio_clases": "09-01",
        "aguinaldo": [],
    },
}
OTRO_PAIS = {
    "comerciales": ["dia_cobro", "previa_navidad"],
    "dia_madre": ("domingo_n", 5, 2),
    "dia_padre": ("domingo_n", 6, 3),
    "inicio_clases": "03-01",
    "aguinaldo": [],
}

DEFAULTS = {
    # Variables de feriado: feriado, víspera y día posterior.
    "feriados": True,
    # "auto" usa las fechas comerciales habituales del país; también se puede
    # dar una lista (por ejemplo ["dia_cobro", "previa_navidad"]) o [] para ninguna.
    "comerciales": "auto",
    # Días del mes en que la mayoría cobra el sueldo (inclusive).
    "dias_cobro": [1, 5],
    # Fechas "MM-DD"; None usa la del país.
    "inicio_clases": None,
    "aguinaldo": None,
}


def opciones(config_fechas: dict | None, pais: str | None) -> dict:
    """Une la configuración del comercio con los valores del país."""
    del_pais = POR_PAIS.get((pais or "").upper(), OTRO_PAIS)
    salida = {**DEFAULTS, **(config_fechas or {})}
    if salida["comerciales"] == "auto":
        salida["comerciales"] = list(del_pais["comerciales"])
    for clave in ("dia_madre", "dia_padre"):
        salida.setdefault(clave, del_pais[clave])
    for clave in ("inicio_clases", "aguinaldo"):
        if salida[clave] is None:
            salida[clave] = del_pais[clave]
    return salida


def variables_activas(config_fechas: dict | None, pais: str | None) -> list[str]:
    """Las variables de fechas especiales que usa el modelo."""
    elegidas = opciones(config_fechas, pais)
    activas = list(VARIABLES_FERIADO) if elegidas["feriados"] else []
    return activas + [v for v in VARIABLES_COMERCIALES if v in elegidas["comerciales"]]


def _domingo_n(anio: int, mes: int, n: int) -> pd.Timestamp:
    """El n-ésimo domingo de un mes."""
    primero = pd.Timestamp(anio, mes, 1)
    primer_domingo = primero + pd.Timedelta(days=(6 - primero.day_of_week) % 7)
    return primer_domingo + pd.Timedelta(weeks=n - 1)


def _fecha_regla(regla: tuple, anio: int) -> pd.Timestamp:
    if regla[0] == "pascua":
        return pd.Timestamp(easter(anio)) + pd.Timedelta(days=regla[1])
    return _domingo_n(anio, regla[1], regla[2])


def _semana_hasta(dia: pd.Timestamp) -> list[pd.Timestamp]:
    """Los 7 días que terminan en `dia` (inclusive)."""
    return [dia - pd.Timedelta(days=k) for k in range(7)]


def _desde(anio: int, mes_dia: str, dias: int) -> list[pd.Timestamp]:
    inicio = pd.Timestamp(f"{anio}-{mes_dia}")
    return [inicio + pd.Timedelta(days=k) for k in range(dias)]


def fechas_comerciales(anios: list[int], elegidas: dict) -> dict[str, set[pd.Timestamp]]:
    """Para cada fecha comercial, el conjunto de días que abarca."""
    salida = {v: set() for v in VARIABLES_COMERCIALES}
    for anio in anios:
        salida["previa_navidad"].update(_desde(anio, "12-18", 7))
        salida["previa_reyes"].update(_desde(anio, "01-02", 4))
        salida["semana_dia_madre"].update(_semana_hasta(_fecha_regla(elegidas["dia_madre"], anio)))
        salida["semana_dia_padre"].update(_semana_hasta(_fecha_regla(elegidas["dia_padre"], anio)))
        inicio = pd.Timestamp(f"{anio}-{elegidas['inicio_clases']}")
        salida["previa_inicio_clases"].update(_semana_hasta(inicio))
        for mes_dia in elegidas["aguinaldo"]:
            salida["aguinaldo"].update(_desde(anio, mes_dia, 7))
    return salida


def marcar(
    datos: pd.DataFrame, config_fechas: dict | None, pais: str | None, subdivision: str | None = None
) -> pd.DataFrame:
    """Agrega las columnas de fechas especiales (0 o 1) a una tabla por hora.

    `datos` necesita las columnas fecha, feriado y cerrado (de
    `calendario.marcar_calendario`). Se calculan todas las columnas; el modelo
    usa solo las activas (ver `variables_activas`).
    """
    salida = datos.copy()
    fecha = pd.to_datetime(salida["fecha"])
    elegidas = opciones(config_fechas, pais)

    sin_marca = pd.Series(False, index=salida.index)
    feriado = salida["feriado"].fillna(False).astype(bool) if "feriado" in salida else sin_marca
    cerrado = salida["cerrado"].fillna(False).astype(bool) if "cerrado" in salida else sin_marca
    anios = sorted(set(fecha.dt.year)) if len(fecha) else []
    # También los feriados del calendario: la víspera de un feriado del lunes
    # siguiente cae dentro de la semana pronosticada.
    del_calendario = calendario.feriados(pais, anios + [anios[-1] + 1] if anios else [], subdivision)
    dias_feriado = set(fecha[feriado]) | set(fecha[cerrado]) | del_calendario
    salida["feriado"] = feriado.astype(int)
    salida["vispera_feriado"] = (fecha + pd.Timedelta(days=1)).isin(dias_feriado).astype(int)
    salida["dia_despues_feriado"] = (fecha - pd.Timedelta(days=1)).isin(dias_feriado).astype(int)

    desde, hasta = elegidas["dias_cobro"]
    salida["dia_cobro"] = fecha.dt.day.between(desde, hasta).astype(int)
    for variable, dias in fechas_comerciales(anios, elegidas).items():
        if variable == "dia_cobro":
            continue
        salida[variable] = fecha.isin(dias).astype(int)
    return salida


def etiquetas_por_dia(tabla: pd.DataFrame, variables: list[str]) -> dict[pd.Timestamp, list[str]]:
    """Las etiquetas (por ejemplo "🎉 Feriado") de cada día, para mostrar en el plan."""
    salida = {}
    for fecha, del_dia in tabla.groupby("fecha"):
        marcas = [ETIQUETAS[v] for v in variables if v in del_dia and del_dia[v].max() == 1]
        if marcas:
            salida[pd.Timestamp(fecha)] = marcas
    return salida


def etiquetas_semana(semana: pd.Timestamp, config: dict) -> dict[pd.Timestamp, list[str]]:
    """Etiquetas de fechas especiales para los 7 días de una semana.

    Muestra todas las fechas elegidas en la configuración, las use o no el
    modelo: sirven para que quien arma los turnos revise esos días.
    """
    cal = config["calendario"]
    dias = pd.DataFrame({"fecha": pd.date_range(semana, periods=7, freq="D")})
    del_calendario = calendario.feriados(
        cal.get("pais_feriados"), sorted({semana.year, (semana + pd.Timedelta(days=6)).year}),
        cal.get("subdivision_feriados"),
    )
    dias["feriado"] = dias["fecha"].isin(del_calendario)
    dias["cerrado"] = dias["fecha"].isin(pd.to_datetime(cal.get("dias_cerrados") or []))
    marcados = marcar(dias, config.get("fechas_especiales"), cal.get("pais_feriados"), cal.get("subdivision_feriados"))
    activas = variables_activas(config.get("fechas_especiales"), cal.get("pais_feriados"))
    return etiquetas_por_dia(marcados, activas)
