"""Genera la versión reducida de Online Retail II por producto para la app.

La pestaña "Qué se vende y cuándo" necesita las ventas por producto. El Excel
original pesa 45 MB, así que se guarda una versión chica:
- el último año (diciembre 2010 a diciembre 2011);
- los 300 productos con más importe vendido;
- sin cancelaciones, cantidades ni precios no positivos (igual que el adaptador).

    python scripts/preparar_demo_productos.py
Escribe datos_demo/demo_uci_productos.parquet.
"""

import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from forecast_demanda.adaptadores import uci  # noqa: E402

PRODUCTOS = 300
DESDE = "2010-12-06"


def main() -> None:
    crudo, _ = uci.leer_crudo(RAIZ / "data" / "raw" / "online_retail_ii.zip")
    ventas = crudo[~crudo["Invoice"].str.startswith("C") & (crudo["Quantity"] > 0) & (crudo["Price"] > 0)]
    ventas = ventas[ventas["InvoiceDate"] >= DESDE].copy()
    ventas["Importe"] = ventas["Quantity"] * ventas["Price"]
    # Algunos códigos son cargos y no productos (envío, comisiones, ajustes).
    ventas = ventas[ventas["StockCode"].str.match(r"^\d")]
    principales = ventas.groupby("StockCode")["Importe"].sum().nlargest(PRODUCTOS).index
    ventas = ventas[ventas["StockCode"].isin(principales)]
    # Una descripción por código (la más frecuente), para no duplicar productos.
    descripcion = ventas.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0]).str.strip()
    salida = (
        ventas.groupby(["Invoice", "InvoiceDate", "StockCode", "Country"], as_index=False)
        .agg(Quantity=("Quantity", "sum"), Importe=("Importe", "sum"))
    )
    salida["Description"] = salida["StockCode"].map(descripcion)
    salida["Importe"] = salida["Importe"].round(2)
    for columna in ("Invoice", "StockCode", "Country", "Description"):
        salida[columna] = salida[columna].astype("category")
    ruta = RAIZ / "datos_demo" / "demo_uci_productos.parquet"
    salida.to_parquet(ruta, index=False, compression="zstd")
    print(f"{ruta.name}: {len(salida):,} filas, {ruta.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
