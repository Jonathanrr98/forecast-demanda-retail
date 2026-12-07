"""Adaptador genérico para un CSV de ventas, por ejemplo la exportación de una caja.

Se configura en el YAML, sin tocar código:

    fuente:
      adaptador: csv_generico
      ruta: data/raw/ventas.csv
      separador: ","
      decimal: "."
      columnas:              # nombre en el CSV -> nombre estándar
        fecha_hora: Fecha y hora
        ticket_id: Nro ticket
        unidades: Cantidad   # opcional
        sucursal: Local      # opcional

Si la fecha y la hora vienen en columnas separadas, se indican `fecha` y
`hora` en lugar de `fecha_hora`.
"""

from pathlib import Path

import pandas as pd


def cargar(fuente: dict, carpeta_cache: Path | None = None) -> pd.DataFrame:
    """Lee el CSV y renombra las columnas al formato estándar."""
    columnas = fuente["columnas"]
    crudo = pd.read_csv(
        fuente["ruta"],
        sep=fuente.get("separador", ","),
        decimal=fuente.get("decimal", "."),
        encoding=fuente.get("codificacion", "utf-8"),
    )
    return convertir(crudo, columnas, fuente.get("formato_fecha"))


def convertir(crudo: pd.DataFrame, columnas: dict, formato_fecha: str | None = None) -> pd.DataFrame:
    """Convierte un DataFrame crudo al formato estándar según el mapeo de columnas."""
    datos = pd.DataFrame()
    if "fecha_hora" in columnas:
        texto = crudo[columnas["fecha_hora"]].astype(str)
    elif "fecha" in columnas and "hora" in columnas:
        texto = crudo[columnas["fecha"]].astype(str) + " " + crudo[columnas["hora"]].astype(str)
    else:
        raise ValueError("Indique 'fecha_hora', o bien 'fecha' y 'hora', en fuente.columnas.")
    datos["fecha_hora"] = pd.to_datetime(texto, format=formato_fecha)
    datos["ticket_id"] = crudo[columnas["ticket_id"]]

    if "unidades" in columnas:
        datos["unidades"] = pd.to_numeric(crudo[columnas["unidades"]], errors="coerce")
        # Devoluciones y ajustes no son demanda.
        datos = datos[datos["unidades"] > 0]
    if "sucursal" in columnas:
        datos["sucursal"] = crudo.loc[datos.index, columnas["sucursal"]]
    return datos.reset_index(drop=True)
