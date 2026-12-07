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
    return tabla[COLUMNAS_CSV].sort_values(["sucursal", "fecha", "hora"]).reset_index(drop=True)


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


def escribir_excel(pronostico: pd.DataFrame, ruta: str | Path, titulo: str = "") -> Path:
    """Excel semanal: una hoja de resumen y una hoja por día con el detalle por hora."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla = tabla_dotacion(pronostico)
    with pd.ExcelWriter(ruta, engine="openpyxl") as excel:
        resumen = resumen_por_dia(tabla)
        resumen.to_excel(excel, sheet_name="Resumen", index=False, startrow=2)
        hoja = excel.sheets["Resumen"]
        hoja["A1"] = titulo or "Dotación sugerida para la semana"
        hoja["A2"] = "Personas calculadas con el pronóstico P80. Una franja = una hora."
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
