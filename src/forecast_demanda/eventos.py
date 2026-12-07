"""Eventos cerca del local cargados por el usuario (partidos, ferias, obras...).

Cada evento tiene fecha, hora de inicio y de fin, nombre, tipo e impacto
(opcional). Para cada evento de la semana pronosticada se decide el ajuste:

1. **Medido en el historial.** Si hay al menos `MINIMO_DIAS` días pasados con
   eventos del mismo tipo, se compara lo que pasó en esas horas con lo
   habitual (el promedio de las 4 semanas anteriores, a la misma hora y el
   mismo día de la semana). Ese cambio se aplica al pronóstico.
2. **Manual.** Si no hay historia suficiente, se usa el impacto que indicó el
   usuario ("algo más", "+20 %"...), y se avisa que es un ajuste manual.
3. Si no hay ninguna de las dos cosas, el evento solo se marca en el plan.

¿Por qué no una variable del modelo? Un evento ocupa pocas horas al año y el
gradient boosting necesita al menos 30 horas parecidas para separar un grupo
(`min_samples_leaf`), así que no podría aprender su efecto. La comparación
directa con lo habitual es más simple de explicar y de revisar.
"""

import re

import numpy as np
import pandas as pd

COLUMNAS = ["fecha", "hora_inicio", "hora_fin", "nombre", "tipo", "impacto"]
TIPOS = {
    "partido": "⚽",
    "recital": "🎵",
    "feria": "🎪",
    "obra en la calle": "🚧",
    "promoción del local": "🏷️",
    "cierre de una calle": "🚫",
    "otro": "📌",
}
IMPACTOS = {"mucho más": 0.40, "algo más": 0.15, "algo menos": -0.15, "mucho menos": -0.40}
MINIMO_DIAS = 2

PLANTILLA = pd.DataFrame(
    [
        {"fecha": "2026-03-14", "hora_inicio": 18, "hora_fin": 21, "nombre": "Clásico en el estadio",
         "tipo": "partido", "impacto": "mucho más"},
        {"fecha": "2026-03-20", "hora_inicio": 8, "hora_fin": 13, "nombre": "Obra en la vereda",
         "tipo": "obra en la calle", "impacto": "-20 %"},
    ],
    columns=COLUMNAS,
)


def leer_impacto(valor) -> float | None:
    """'algo más' -> 0.15; '+20 %' o '20' -> 0.20; '-10%' -> -0.10; vacío -> None."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    texto = str(valor).strip().lower()
    if not texto:
        return None
    if texto in IMPACTOS:
        return IMPACTOS[texto]
    numero = re.fullmatch(r"([+-]?\s*\d+(?:[.,]\d+)?)\s*%?", texto)
    if numero:
        return float(numero.group(1).replace(" ", "").replace(",", ".")) / 100
    raise ValueError(f"No se entiende el impacto '{valor}'. Usa 'algo más', 'mucho menos' o un porcentaje como +20 %.")


def normalizar(eventos: pd.DataFrame) -> pd.DataFrame:
    """Limpia la tabla de eventos: descarta filas vacías y valida cada columna.

    `hora_fin` es la hora en que termina: un evento de 18 a 21 afecta las
    franjas de las 18, 19 y 20 h.
    """
    if eventos is None or eventos.empty:
        return pd.DataFrame(columns=COLUMNAS + ["efecto_manual"])
    tabla = eventos.reindex(columns=COLUMNAS).copy()
    tabla = tabla.dropna(subset=["fecha"])
    tabla = tabla[tabla["fecha"].astype(str).str.strip() != ""]
    tabla["fecha"] = pd.to_datetime(tabla["fecha"], dayfirst=False, errors="coerce").dt.normalize()
    if tabla["fecha"].isna().any():
        raise ValueError("Hay fechas que no se entienden. Usa el formato AAAA-MM-DD, por ejemplo 2026-03-14.")
    tabla["hora_inicio"] = pd.to_numeric(tabla["hora_inicio"], errors="coerce").fillna(0).astype(int).clip(0, 23)
    tabla["hora_fin"] = pd.to_numeric(tabla["hora_fin"], errors="coerce").fillna(24).astype(int).clip(1, 24)
    tabla.loc[tabla["hora_fin"] <= tabla["hora_inicio"], "hora_fin"] = tabla["hora_inicio"] + 1
    tabla["tipo"] = tabla["tipo"].fillna("otro").astype(str).str.strip().str.lower().replace("", "otro")
    tabla["nombre"] = tabla["nombre"].fillna("").astype(str).str.strip()
    tabla.loc[tabla["nombre"] == "", "nombre"] = tabla["tipo"]
    tabla["efecto_manual"] = [leer_impacto(v) for v in tabla["impacto"]]
    return tabla.reset_index(drop=True)


def _horas_del_evento(datos: pd.DataFrame, evento: pd.Series) -> pd.Series:
    return (
        (pd.to_datetime(datos["fecha"]) == evento["fecha"])
        & (datos["hora"] >= evento["hora_inicio"])
        & (datos["hora"] < evento["hora_fin"])
    )


def efecto_historico(tabla: pd.DataFrame, eventos: pd.DataFrame, tipo: str, antes_de: pd.Timestamp) -> dict | None:
    """Cambio medido en eventos pasados de un tipo, frente a lo habitual.

    `tabla` es la salida de `features.agregar_features` de una sucursal
    (necesita y, prom_4sem, abierto, fecha y hora). Devuelve None si hay menos
    de `MINIMO_DIAS` días con datos.
    """
    pasados = eventos[(eventos["tipo"] == tipo) & (eventos["fecha"] < antes_de)]
    if pasados.empty:
        return None
    marca = pd.Series(False, index=tabla.index)
    for _, evento in pasados.iterrows():
        marca |= _horas_del_evento(tabla, evento)
    horas = tabla[marca & tabla["abierto"] & tabla["y"].notna() & tabla["prom_4sem"].notna()]
    dias = horas["fecha"].nunique()
    habitual = horas["prom_4sem"].sum()
    if dias < MINIMO_DIAS or habitual <= 0:
        return None
    return {"efecto": float(horas["y"].sum() / habitual - 1), "dias": int(dias)}


def ajustes_de_la_semana(
    eventos: pd.DataFrame, tabla: pd.DataFrame | None, semana: pd.Timestamp
) -> pd.DataFrame:
    """Los eventos de la semana con el ajuste que corresponde a cada uno.

    Agrega las columnas `efecto` (proporción, por ejemplo 0.2 = 20 % más),
    `origen` ("medido", "manual" o "sin ajuste") y `dias_medidos`.
    """
    fin = semana + pd.Timedelta(days=7)
    de_la_semana = eventos[(eventos["fecha"] >= semana) & (eventos["fecha"] < fin)]
    de_la_semana = de_la_semana.sort_values(["fecha", "hora_inicio"]).copy()
    efectos, origenes, dias = [], [], []
    for _, evento in de_la_semana.iterrows():
        medido = efecto_historico(tabla, eventos, evento["tipo"], semana) if tabla is not None else None
        if medido is not None:
            efectos.append(medido["efecto"])
            origenes.append("medido")
            dias.append(medido["dias"])
        elif evento["efecto_manual"] is not None and not pd.isna(evento["efecto_manual"]):
            efectos.append(float(evento["efecto_manual"]))
            origenes.append("manual")
            dias.append(0)
        else:
            efectos.append(0.0)
            origenes.append("sin ajuste")
            dias.append(0)
    de_la_semana["efecto"] = efectos
    de_la_semana["origen"] = origenes
    de_la_semana["dias_medidos"] = dias
    return de_la_semana.reset_index(drop=True)


def aplicar(pronostico: pd.DataFrame, ajustes: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Multiplica la demanda pronosticada de las horas de cada evento por (1 + efecto).

    Si dos eventos se superponen, los efectos se multiplican. Agrega la
    columna `evento` con el ícono y el nombre, para marcar esas horas.
    """
    salida = pronostico.copy()
    salida["evento"] = ""
    for _, evento in ajustes.iterrows():
        horas = _horas_del_evento(salida, evento)
        factor = max(0.0, 1 + evento["efecto"])
        salida.loc[horas, columnas] = salida.loc[horas, columnas] * factor
        marca = f"{TIPOS.get(evento['tipo'], '📌')} {evento['nombre']}"
        salida.loc[horas, "evento"] = np.where(
            salida.loc[horas, "evento"] == "", marca, salida.loc[horas, "evento"] + " · " + marca
        )
    return salida


def frase(evento: pd.Series, nombre_demanda: str, nombres_dia: list[str]) -> str:
    """'El sábado se esperan unos 20 % más clientes entre las 18 y las 21 h por el evento "X" (...).'"""
    dia = nombres_dia[evento["fecha"].day_of_week].lower()
    icono = TIPOS.get(evento["tipo"], "📌")
    horario = f"entre las {evento['hora_inicio']} y las {evento['hora_fin']} h"
    if evento["origen"] == "sin ajuste":
        return (
            f"{icono} El {dia} {horario} está el evento \"{evento['nombre']}\". No se ajustó el pronóstico: "
            "indica un impacto si esperas un cambio."
        )
    cambio = abs(round(evento["efecto"] * 100))
    sentido = "más" if evento["efecto"] >= 0 else "menos"
    base = f"{icono} El {dia} se esperan unos {cambio} % {sentido} {nombre_demanda} {horario} por el evento \"{evento['nombre']}\""
    if evento["origen"] == "medido":
        return base + f" (medido en {evento['dias_medidos']} días con eventos de tipo {evento['tipo']} en tu historial)."
    return base + " (**ajuste manual**: lo indicaste tú, no se aprendió de los datos)."
