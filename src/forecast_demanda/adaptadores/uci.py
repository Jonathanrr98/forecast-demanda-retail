"""Adaptador para Online Retail II (UCI Machine Learning Repository, id 502).

Tienda online del Reino Unido, diciembre 2009 a diciembre 2011.
Licencia CC BY 4.0. https://archive.ics.uci.edu/dataset/502/online+retail+ii

Particularidades que se tratan aquí:
- El Excel tiene dos hojas que se superponen del 1 al 9 de diciembre de 2010:
  esas facturas aparecen dos veces y se dejan solo las de la segunda hoja.
- Las facturas que empiezan con "C" son cancelaciones.
- Hay cantidades negativas o cero (devoluciones, ajustes) y precios en cero o
  negativos (ajustes contables, regalos): no son ventas y se quitan.
"""

import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ARCHIVO_EXCEL = "online_retail_II.xlsx"


def descargar(ruta_zip: Path, url: str = URL) -> Path:
    """Descarga el ZIP de UCI si todavía no existe."""
    ruta_zip = Path(ruta_zip)
    if not ruta_zip.exists():
        ruta_zip.parent.mkdir(parents=True, exist_ok=True)
        print(f"Descargando {url} ...")
        urllib.request.urlretrieve(url, ruta_zip)
    return ruta_zip


def leer_crudo(ruta_zip: Path) -> tuple[pd.DataFrame, int]:
    """Lee las dos hojas del Excel y quita la superposición entre ellas.

    Devuelve los datos y cuántas filas repetidas se quitaron.
    """
    tipos = {"Invoice": str, "StockCode": str, "Description": str}
    with zipfile.ZipFile(ruta_zip) as z, z.open(ARCHIVO_EXCEL) as archivo:
        hojas = pd.read_excel(archivo, sheet_name=None, dtype=tipos)
    primera, segunda = list(hojas.values())
    repetidas = primera["Invoice"].isin(set(segunda["Invoice"]))
    unido = pd.concat([primera[~repetidas], segunda], ignore_index=True)
    return unido, int(repetidas.sum())


def limpiar(crudo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Quita lo que no es una venta y convierte al formato estándar.

    Devuelve el DataFrame limpio y un reporte con cuántas filas se quitaron
    por cada motivo (para documentarlo).
    """
    es_cancelacion = crudo["Invoice"].str.startswith("C")
    cantidad_no_positiva = crudo["Quantity"] <= 0
    precio_no_positivo = crudo["Price"] <= 0
    quitar = es_cancelacion | cantidad_no_positiva | precio_no_positivo

    reporte = {
        "filas_originales": len(crudo),
        "cancelaciones": int(es_cancelacion.sum()),
        "cantidad_no_positiva": int(cantidad_no_positiva.sum()),
        "precio_no_positivo": int(precio_no_positivo.sum()),
        "filas_quitadas": int(quitar.sum()),
        "filas_finales": int((~quitar).sum()),
    }

    ventas = crudo[~quitar]
    limpio = pd.DataFrame(
        {
            "fecha_hora": ventas["InvoiceDate"],
            "ticket_id": ventas["Invoice"],
            "unidades": ventas["Quantity"],
        }
    )
    return limpio.reset_index(drop=True), reporte


def cargar(fuente: dict, carpeta_cache: Path) -> pd.DataFrame:
    """Descarga (si hace falta), lee y limpia los datos.

    Leer el Excel tarda alrededor de un minuto, así que el resultado limpio
    se guarda en Parquet y las siguientes ejecuciones lo leen de ahí.
    """
    cache = Path(carpeta_cache) / "transacciones_uci.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    ruta_zip = descargar(Path(fuente["ruta"]), fuente.get("url", URL))
    crudo, filas_repetidas = leer_crudo(ruta_zip)
    limpio, reporte = limpiar(crudo)
    reporte = {"filas_repetidas_entre_hojas": filas_repetidas, **reporte}
    print("Limpieza Online Retail II:", reporte)
    cache.parent.mkdir(parents=True, exist_ok=True)
    limpio.to_parquet(cache, index=False)
    with open(cache.with_name("reporte_limpieza_uci.json"), "w", encoding="utf-8") as archivo:
        json.dump(reporte, archivo, indent=2)
    return limpio
