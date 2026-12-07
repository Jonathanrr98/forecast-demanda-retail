"""Adaptadores: convierten cada fuente de datos al formato estándar.

Para sumar una fuente nueva, se escribe un módulo con una función
`cargar(fuente, carpeta_cache)` y se registra en ADAPTADORES.
"""

from pathlib import Path

import pandas as pd

from forecast_demanda.adaptadores import csv_generico, uci
from forecast_demanda.config import ruta_proyecto
from forecast_demanda.esquema import validar_transacciones

ADAPTADORES = {
    "uci_online_retail": uci.cargar,
    "csv_generico": csv_generico.cargar,
}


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
