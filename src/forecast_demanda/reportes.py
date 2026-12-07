"""Salidas para el negocio: el CSV para Relevo y un Excel semanal."""

from pathlib import Path

import pandas as pd

from forecast_demanda.graficos import NOMBRES_DIA

# Contrato del CSV que lee Relevo. Si cambia, hay que avisar a quien lo consume.
COLUMNAS_CSV = ["sucursal", "fecha", "hora", "demanda_p50", "demanda_p80", "personas_sugeridas", "metodo"]


def tabla_dotacion(pronostico: pd.DataFrame) -> pd.DataFrame:
    """Da formato al pronóstico según el contrato del CSV.

    - fecha: AAAA-MM-DD
    - hora: hora de inicio de la franja (0 a 23); la franja dura una hora.
    - demanda_p50 / demanda_p80: demanda esperada (tickets, pedidos o clientes), con un decimal.
    - personas_sugeridas: entero, calculado con el cuantil configurado.
    - metodo: método de pronóstico usado para esa sucursal.
    Solo se incluyen las horas en que el comercio atiende.
    """
    tabla = pronostico.copy()
    tabla["fecha"] = pd.to_datetime(tabla["fecha"]).dt.strftime("%Y-%m-%d")
    tabla["hora"] = tabla["hora"].astype(int)
    tabla[["demanda_p50", "demanda_p80"]] = tabla[["demanda_p50", "demanda_p80"]].round(1)
    tabla["personas_sugeridas"] = tabla["personas_sugeridas"].astype(int)
    # Si hay eventos cargados en la app, se agrega una columna al final con su nombre.
    columnas = COLUMNAS_CSV + (["evento"] if "evento" in tabla else [])
    return tabla[columnas].sort_values(["sucursal", "fecha", "hora"]).reset_index(drop=True)


def escribir_csv(pronostico: pd.DataFrame, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla_dotacion(pronostico).to_csv(ruta, index=False)
    return ruta


def resumen_por_dia(tabla: pd.DataFrame) -> pd.DataFrame:
    """Totales por sucursal y día: horas abiertas, demanda y horas-persona."""
    resumen = (
        tabla.groupby(["sucursal", "fecha"])
        .agg(
            horas_abiertas=("hora", "size"),
            abre=("hora", "min"),
            cierra=("hora", "max"),
            demanda_total_p50=("demanda_p50", "sum"),
            demanda_total_p80=("demanda_p80", "sum"),
            horas_persona=("personas_sugeridas", "sum"),
            maximo_personas=("personas_sugeridas", "max"),
        )
        .reset_index()
    )
    resumen["cierra"] = resumen["cierra"] + 1
    dias = pd.to_datetime(resumen["fecha"]).dt.day_of_week
    resumen.insert(2, "dia", [NOMBRES_DIA[d] for d in dias])
    return resumen.round(1)


def cambios_de_turno_por_defecto(tabla: pd.DataFrame) -> list[int]:
    """Un cambio de turno a mitad del horario más amplio de la semana."""
    return [int(round((tabla["hora"].min() + tabla["hora"].max() + 1) / 2))]


def dotacion_por_turno(tabla: pd.DataFrame, cambios: list[int]) -> pd.DataFrame:
    """Agrupa la dotación por hora en turnos.

    `cambios` son las horas en que empieza un turno nuevo (por ejemplo [13]
    arma un turno hasta las 13 y otro desde las 13). Cada turno lleva las
    personas de su hora más exigente, para que ninguna hora quede corta; a
    cambio, sobra gente en las horas más tranquilas del turno. Por eso se
    devuelven las horas-persona de ambos planes.
    """
    cortes = sorted(set(int(c) for c in cambios))
    tabla = tabla.assign(turno=tabla["hora"].apply(lambda h: sum(h >= c for c in cortes) + 1))
    turnos = (
        tabla.groupby(["sucursal", "fecha", "turno"])
        .agg(
            inicio=("hora", "min"),
            fin=("hora", "max"),
            horas=("hora", "size"),
            personas=("personas_sugeridas", "max"),
            personas_minimas=("personas_sugeridas", "min"),
            horas_persona_por_hora=("personas_sugeridas", "sum"),
        )
        .reset_index()
    )
    turnos["fin"] = turnos["fin"] + 1
    turnos["horas_persona_turno"] = turnos["personas"] * turnos["horas"]
    dias = pd.to_datetime(turnos["fecha"]).dt.day_of_week
    turnos.insert(2, "dia", [NOMBRES_DIA[d] for d in dias])
    turnos["horario"] = [f"{i:02d}:00 a {f:02d}:00" for i, f in zip(turnos["inicio"], turnos["fin"])]
    return turnos


def escribir_excel(
    pronostico: pd.DataFrame,
    ruta: str | Path,
    titulo: str = "",
    cambios_de_turno: list[int] | None = None,
    cuantil: float = 0.8,
) -> Path:
    """Excel semanal: resumen, turnos (si se indican) y una hoja por día con el detalle por hora."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla = tabla_dotacion(pronostico)
    with pd.ExcelWriter(ruta, engine="openpyxl") as excel:
        resumen = resumen_por_dia(tabla)
        resumen.to_excel(excel, sheet_name="Resumen", index=False, startrow=2)
        hoja = excel.sheets["Resumen"]
        hoja["A1"] = titulo or "Dotación sugerida para la semana"
        nombre_plan = {0.5: "plan ajustado", 0.8: "plan con margen", 0.9: "plan prudente"}.get(cuantil, f"P{round(cuantil * 100)}")
        hoja["A2"] = f"Personas calculadas con el {nombre_plan}. Una franja = una hora."
        if cambios_de_turno:
            turnos = dotacion_por_turno(tabla, cambios_de_turno)
            turnos[["sucursal", "fecha", "dia", "turno", "horario", "personas", "horas_persona_turno"]].rename(
                columns={"horas_persona_turno": "horas_persona"}
            ).to_excel(excel, sheet_name="Turnos", index=False, startrow=2)
            excel.sheets["Turnos"]["A1"] = "Turnos: cada uno con las personas de su hora más exigente."
        for (sucursal, fecha), del_dia in tabla.groupby(["sucursal", "fecha"]):
            fecha_ts = pd.Timestamp(fecha)
            nombre = f"{NOMBRES_DIA[fecha_ts.day_of_week][:3]} {fecha_ts:%d-%m}"
            if tabla["sucursal"].nunique() > 1:
                nombre = f"{sucursal[:18]} {nombre}"
            detalle = del_dia.assign(franja=[f"{h:02d}:00–{h + 1:02d}:00" for h in del_dia["hora"]])
            detalle[["franja", "demanda_p50", "demanda_p80", "personas_sugeridas"]].to_excel(
                excel, sheet_name=nombre[:31], index=False
            )
        for hoja in excel.sheets.values():
            for columna in hoja.columns:
                ancho = max(len(str(celda.value or "")) for celda in columna)
                hoja.column_dimensions[columna[0].column_letter].width = min(max(ancho + 2, 10), 40)
    return ruta
