"""Formato estándar de entrada: una fila por línea de venta (o por ticket).

Cualquier fuente de datos se convierte a este formato con un adaptador.
A partir de aquí, el resto del sistema no sabe de dónde vienen los datos.

| columna      | obligatoria | descripción                                   |
|--------------|-------------|-----------------------------------------------|
| fecha_hora   | sí          | momento de la venta                           |
| ticket_id    | sí          | identificador del ticket, factura o pedido    |
| unidades     | no          | unidades vendidas en la línea                 |
| sucursal     | no          | nombre de la sucursal (por defecto principal) |
"""

import pandas as pd

COLUMNAS_OBLIGATORIAS = ["fecha_hora", "ticket_id"]
SUCURSAL_POR_DEFECTO = "principal"


def validar_transacciones(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y normaliza un DataFrame en el formato estándar.

    Devuelve una copia con tipos correctos y las columnas opcionales
    completadas. Lanza ValueError con un mensaje claro si algo falta.
    """
    faltantes = [c for c in COLUMNAS_OBLIGATORIAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {faltantes}")

    datos = df.copy()
    datos["fecha_hora"] = pd.to_datetime(datos["fecha_hora"], errors="coerce")
    if datos["fecha_hora"].isna().any():
        n = int(datos["fecha_hora"].isna().sum())
        raise ValueError(f"Hay {n} filas con fecha_hora vacía o inválida.")
    if datos["ticket_id"].isna().any():
        n = int(datos["ticket_id"].isna().sum())
        raise ValueError(f"Hay {n} filas sin ticket_id.")
    datos["ticket_id"] = datos["ticket_id"].astype(str)

    if "unidades" in datos.columns:
        datos["unidades"] = pd.to_numeric(datos["unidades"], errors="coerce")
        if (datos["unidades"] < 0).any():
            raise ValueError("Hay unidades negativas: deben quitarse en el adaptador.")
    else:
        # Sin detalle de unidades, cada fila cuenta como una unidad.
        datos["unidades"] = 1

    if "sucursal" not in datos.columns:
        datos["sucursal"] = SUCURSAL_POR_DEFECTO
    datos["sucursal"] = datos["sucursal"].fillna(SUCURSAL_POR_DEFECTO).astype(str)

    columnas = ["sucursal", "fecha_hora", "ticket_id", "unidades"]
    return datos[columnas].sort_values(["sucursal", "fecha_hora"]).reset_index(drop=True)
