"""Adaptador genérico para un CSV de ventas, por ejemplo la exportación de una caja.

También lee archivos Parquet (según la extensión de `ruta`).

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

Opcionales:
    url: https://...          # se descarga a `ruta` si el archivo no existe
    formato_fecha: "%d-%m-%Y %H:%M"
    excluir:                  # filas que no son ventas, por columna del archivo
      Item: [Adjustment]
"""

import urllib.request
from pathlib import Path

import pandas as pd


def cargar(fuente: dict, carpeta_cache: Path | None = None) -> pd.DataFrame:
    """Lee el archivo y renombra las columnas al formato estándar."""
    ruta = Path(fuente["ruta"])
    if not ruta.exists() and fuente.get("url"):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando {fuente['url']} ...")
        urllib.request.urlretrieve(fuente["url"], ruta)

    if ruta.suffix == ".parquet" or ruta.suffix == ".pq":
        crudo = pd.read_parquet(ruta)
    else:
        crudo = pd.read_csv(
            ruta,
            sep=fuente.get("separador", ","),
            decimal=fuente.get("decimal", "."),
            encoding=fuente.get("codificacion", "utf-8"),
        )
    for columna, valores in (fuente.get("excluir") or {}).items():
        crudo = crudo[~crudo[columna].isin(valores)]
    return convertir(crudo, fuente["columnas"], fuente.get("formato_fecha"))


def convertir(crudo: pd.DataFrame, columnas: dict, formato_fecha: str | None = None) -> pd.DataFrame:
    """Convierte un DataFrame crudo al formato estándar según el mapeo de columnas."""
    datos = pd.DataFrame()
    if "fecha_hora" in columnas:
        texto = crudo[columnas["fecha_hora"]].astype(str)
    elif "fecha" in columnas and "hora" in columnas:
        texto = crudo[columnas["fecha"]].astype(str) + " " + crudo[columnas["hora"]].astype(str)
    else:
        raise ValueError("Indique 'fecha_hora', o bien 'fecha' y 'hora', en fuente.columnas.")
    if formato_fecha:
        datos["fecha_hora"] = pd.to_datetime(texto, format=formato_fecha)
    else:
        # Sin formato explícito se asume día antes que mes (01/02/2024 es el
        # 1 de febrero), como se escribe en Uruguay y casi toda Latinoamérica.
        # Las fechas ISO (2024-02-01) se leen bien igual.
        es_iso = texto.str.strip().str.match(r"^\d{4}-")
        fechas = pd.Series(pd.NaT, index=texto.index, dtype="datetime64[ns]")
        fechas[es_iso] = pd.to_datetime(texto[es_iso], format="ISO8601")
        fechas[~es_iso] = pd.to_datetime(texto[~es_iso], dayfirst=True, format="mixed")
        datos["fecha_hora"] = fechas
    datos["ticket_id"] = crudo[columnas["ticket_id"]]

    if "unidades" in columnas:
        datos["unidades"] = pd.to_numeric(crudo[columnas["unidades"]], errors="coerce")
        # Devoluciones y ajustes no son demanda.
        datos = datos[datos["unidades"] > 0]
    if "sucursal" in columnas:
        datos["sucursal"] = crudo.loc[datos.index, columnas["sucursal"]]
    return datos.reset_index(drop=True)
