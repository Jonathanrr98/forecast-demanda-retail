"""Adaptadores: convierten cada fuente de datos al formato estándar.

Para sumar una fuente nueva, se escribe un módulo con una función
`cargar(fuente, carpeta_cache)` y se registra en ADAPTADORES.
"""

from pathlib import Path

import pandas as pd

from forecast_demanda import datos
from forecast_demanda.adaptadores import csv_generico, uci
from forecast_demanda.config import ruta_proyecto
from forecast_demanda.esquema import validar_transacciones

ADAPTADORES = {
    "uci_online_retail": uci.cargar,
    "csv_generico": csv_generico.cargar,
}


def cargar_agregado(config: dict) -> pd.DataFrame:
    """Demanda por sucursal y hora, venga el archivo por venta o ya sumado por hora."""
    fuente = config["fuente"]
    if fuente.get("tipo", "por_venta") == "totales_por_hora":
        if fuente["adaptador"] != "csv_generico":
            raise ValueError("Los totales por hora solo se leen con el adaptador csv_generico.")
        fuente = {**fuente, "ruta": ruta_proyecto(config, fuente["ruta"])}
        return csv_generico.cargar_totales(fuente)
    return datos.agregar_por_hora(cargar_transacciones(config))


def cargar_transacciones(config: dict) -> pd.DataFrame:
    """Carga las transacciones de la fuente configurada, ya validadas."""
    fuente = dict(config["fuente"])
    nombre = fuente["adaptador"]
    if nombre not in ADAPTADORES:
        raise ValueError(f"Adaptador desconocido: {nombre}. Opciones: {list(ADAPTADORES)}")
    if "ruta" in fuente:
        fuente["ruta"] = ruta_proyecto(config, fuente["ruta"])
    carpeta_cache = Path(ruta_proyecto(config, config["salidas"]["carpeta_datos"]))
    crudo = ADAPTADORES[nombre](fuente, carpeta_cache)
    return validar_transacciones(crudo)
