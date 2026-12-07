"""Adaptador genérico para un CSV de ventas, por ejemplo la exportación de una caja.

También lee archivos Parquet (según la extensión de `ruta`).

Se configura en el YAML, sin tocar código:

    fuente:
      adaptador: csv_generico
      ruta: data/raw/ventas.csv
      tipo: por_venta        # o totales_por_hora (con la columna `cantidad`)
      separador: ","         # "auto" lo detecta
      decimal: "."
      columnas:              # nombre en el CSV -> nombre estándar
        fecha_hora: Fecha y hora
        ticket_id: Nro ticket
        unidades: Cantidad   # opcional
        sucursal: Local      # opcional

Si la fecha y la hora vienen en columnas separadas, se indican `fecha` y
`hora` en lugar de `fecha_hora`. Si no hay número de ticket, se omite
`ticket_id` y cada fila cuenta como una venta.

Si el archivo ya trae totales por hora (por ejemplo, una exportación con
"clientes por hora"), se usa `totales_por_hora` en lugar de `convertir`.

También lee Excel (.xlsx, primera hoja). Si no se indica la codificación,
prueba UTF-8 y, si falla, Latin-1 (habitual en exportaciones de cajas).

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
    return convertir(leer(fuente), fuente["columnas"], fuente.get("formato_fecha"))


def cargar_totales(fuente: dict) -> pd.DataFrame:
    """Lee un archivo de totales por hora (`tipo: totales_por_hora`)."""
    return totales_por_hora(leer(fuente), fuente["columnas"], fuente.get("formato_fecha"))


def leer(fuente: dict) -> pd.DataFrame:
    """Lee el archivo tal cual (CSV, Excel o Parquet) y quita las filas excluidas."""
    ruta = Path(fuente["ruta"])
    if not ruta.exists() and fuente.get("url"):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando {fuente['url']} ...")
        urllib.request.urlretrieve(fuente["url"], ruta)

    if ruta.suffix in (".parquet", ".pq"):
        crudo = pd.read_parquet(ruta)
    elif ruta.suffix == ".xlsx":
        crudo = pd.read_excel(ruta, sheet_name=0)
    else:
        separador = fuente.get("separador", ",")
        opciones = {"sep": None, "engine": "python"} if separador == "auto" else {"sep": separador}
        codificaciones = [fuente["codificacion"]] if fuente.get("codificacion") else ["utf-8", "latin-1"]
        for codificacion in codificaciones:
            try:
                crudo = pd.read_csv(ruta, decimal=fuente.get("decimal", "."), encoding=codificacion, **opciones)
                break
            except UnicodeDecodeError:
                if codificacion == codificaciones[-1]:
                    raise
    for columna, valores in (fuente.get("excluir") or {}).items():
        crudo = crudo[~crudo[columna].isin(valores)]
    return crudo


def _texto_fecha_hora(crudo: pd.DataFrame, columnas: dict) -> pd.Series:
    """Une fecha y hora en un texto. Acepta columnas ya leídas como fechas (Excel)."""
    if "fecha_hora" in columnas:
        valores = crudo[columnas["fecha_hora"]]
        if pd.api.types.is_datetime64_any_dtype(valores):
            return valores.dt.strftime("%Y-%m-%d %H:%M:%S")
        return valores.astype(str)
    if "fecha" in columnas and "hora" in columnas:
        fecha, hora = crudo[columnas["fecha"]], crudo[columnas["hora"]]
        if pd.api.types.is_datetime64_any_dtype(fecha):
            fecha = fecha.dt.strftime("%Y-%m-%d")
        if pd.api.types.is_datetime64_any_dtype(hora):
            hora = hora.dt.strftime("%H:%M:%S")
        return fecha.astype(str) + " " + hora.astype(str)
    raise ValueError("Indica 'fecha_hora', o bien 'fecha' y 'hora', en las columnas.")


def leer_fechas(texto: pd.Series, formato_fecha: str | None = None) -> pd.Series:
    """Convierte textos a fechas. Los que no se pueden leer quedan como NaT.

    Sin formato explícito se asume día antes que mes (01/02/2024 es el 1 de
    febrero), como se escribe en Uruguay y casi toda Latinoamérica. Las fechas
    ISO (2024-02-01) se leen bien igual.
    """
    texto = texto.astype(str).str.strip()
    if formato_fecha:
        return pd.to_datetime(texto, format=formato_fecha, errors="coerce")
    es_iso = texto.str.match(r"^\d{4}-")
    fechas = pd.Series(pd.NaT, index=texto.index, dtype="datetime64[ns]")
    if es_iso.any():
        fechas[es_iso] = pd.to_datetime(texto[es_iso], format="ISO8601", errors="coerce")
    if (~es_iso).any():
        fechas[~es_iso] = pd.to_datetime(texto[~es_iso], dayfirst=True, format="mixed", errors="coerce")
    return fechas


def _anotar(informe: dict | None, clave: str, valor: int) -> None:
    if informe is not None:
        informe[clave] = informe.get(clave, 0) + int(valor)


def convertir(
    crudo: pd.DataFrame, columnas: dict, formato_fecha: str | None = None, informe: dict | None = None
) -> pd.DataFrame:
    """Convierte un DataFrame crudo al formato estándar según el mapeo de columnas.

    Las filas con fecha ilegible y las de unidades no positivas se descartan.
    Si se pasa `informe` (un diccionario), se anotan ahí cuántas filas se
    leyeron y cuántas se descartaron por cada motivo.
    """
    _anotar(informe, "filas_leidas", len(crudo))
    datos = pd.DataFrame(index=crudo.index)
    datos["fecha_hora"] = leer_fechas(_texto_fecha_hora(crudo, columnas), formato_fecha)
    if columnas.get("ticket_id"):
        datos["ticket_id"] = crudo[columnas["ticket_id"]]
    else:
        # Sin número de ticket, cada fila es una venta distinta.
        datos["ticket_id"] = crudo.index.astype(str)

    sin_fecha = datos["fecha_hora"].isna()
    _anotar(informe, "fecha_ilegible", sin_fecha.sum())
    datos = datos[~sin_fecha]

    if "unidades" in columnas:
        datos["unidades"] = pd.to_numeric(crudo.loc[datos.index, columnas["unidades"]], errors="coerce")
        # Devoluciones y ajustes no son demanda.
        no_positivas = ~(datos["unidades"] > 0)
        _anotar(informe, "unidades_no_positivas", no_positivas.sum())
        datos = datos[~no_positivas]
    if "sucursal" in columnas:
        datos["sucursal"] = crudo.loc[datos.index, columnas["sucursal"]]
    return datos.reset_index(drop=True)


def totales_por_hora(
    crudo: pd.DataFrame, columnas: dict, formato_fecha: str | None = None, informe: dict | None = None
) -> pd.DataFrame:
    """Lee un archivo que ya trae la demanda sumada por hora.

    `columnas` indica la fecha y hora (como en `convertir`), `cantidad` (la
    columna con clientes, tickets o ventas de esa hora) y, si hay, `sucursal`.
    Devuelve el mismo formato que `datos.agregar_por_hora`.
    """
    _anotar(informe, "filas_leidas", len(crudo))
    datos = pd.DataFrame(index=crudo.index)
    datos["fecha_hora"] = leer_fechas(_texto_fecha_hora(crudo, columnas), formato_fecha).dt.floor("h")
    datos["tickets"] = pd.to_numeric(crudo[columnas["cantidad"]], errors="coerce")
    datos["sucursal"] = crudo[columnas["sucursal"]].astype(str) if columnas.get("sucursal") else "principal"

    sin_fecha = datos["fecha_hora"].isna()
    sin_cantidad = ~sin_fecha & ~(datos["tickets"] >= 0)
    _anotar(informe, "fecha_ilegible", sin_fecha.sum())
    _anotar(informe, "cantidad_invalida", sin_cantidad.sum())
    datos = datos[~sin_fecha & ~sin_cantidad]

    agregado = datos.groupby(["sucursal", "fecha_hora"], as_index=False)["tickets"].sum()
    agregado["unidades"] = agregado["tickets"]
    return agregado
