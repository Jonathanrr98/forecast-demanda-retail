"""Lectura de la configuración de un comercio (archivo YAML).

Cada comercio tiene su propio YAML en `configs/`. Todo lo que cambia entre
comercios (fuente de datos, horario, feriados, capacidad del personal) vive
ahí, de modo que adaptar el sistema no requiere tocar el código.
"""

from copy import deepcopy
from pathlib import Path

import yaml

# Valores por defecto. El YAML del comercio solo necesita indicar lo que cambia.
DEFAULTS = {
    "nombre": "Comercio",
    "fuente": {
        "adaptador": "csv_generico",
    },
    "calendario": {
        # "auto" detecta el horario desde los datos; también se puede indicar
        # un horario fijo, por ejemplo {"lunes": [8, 18], ...} (abre a las 8,
        # la última franja que atiende empieza a las 17).
        "horario": "auto",
        # Una hora entra al horario si tuvo ventas en al menos esta proporción
        # de los días abiertos de ese día de la semana.
        "umbral_horario": 0.5,
        # Un día de la semana se considera de apertura si tuvo ventas en al
        # menos esta proporción de las semanas.
        "umbral_dia_abierto": 0.5,
        "pais_feriados": None,
        "subdivision_feriados": None,  # por ejemplo "SCT" (Escocia)
        # Si es False, los feriados se tratan como días normales; los cierres
        # reales se detectan igual porque esos días no hay ventas.
        "cierra_en_feriados": True,
        "dias_cerrados": [],  # fechas puntuales "AAAA-MM-DD"
    },
    # Feriados y fechas comerciales como variables del modelo
    # (ver fechas_especiales.py).
    "fechas_especiales": {
        # "auto": se prueban con y sin estas variables en las semanas pasadas y
        # se usan solo si bajan el error. True o False fuerzan la decisión.
        "usar": "auto",
        # En "auto", cuánto tiene que bajar el error (WAPE) para usarlas.
        "mejora_minima": 0.002,
        "feriados": True,
        "comerciales": "auto",  # las habituales del país de los feriados
        "dias_cobro": [1, 5],
        "inicio_clases": None,  # "MM-DD"; None usa la del país
        "aguinaldo": None,  # lista de "MM-DD"; None usa la del país
    },
    "demanda": {
        "variable": "tickets",  # "tickets" (pedidos únicos) o "unidades"
        "nombre": "pedidos",  # cómo se llama la demanda en gráficos: pedidos, clientes...
    },
    "modelo": {
        "semanas_prueba": 10,
        "semanas_historia_minima": 8,
        # P50: plan ajustado; P80: plan con margen; P90: plan prudente.
        "cuantiles": [0.5, 0.8, 0.9],
        # Corrige el P80 y el P90 con los errores de las semanas de prueba
        # (ajuste conformal, ver calibracion.py).
        "calibrar": True,
        "semanas_minimas_calibracion": 2,
        "semilla": 42,
    },
    "dotacion": {
        "metodo": "capacidad",  # "capacidad" o "erlang_c"
        "cuantil": 0.8,
        "dotacion_minima": 1,
        "clientes_por_persona_hora": 6,
        # Solo para Erlang C:
        "minutos_atencion": 8,
        "nivel_servicio": 0.8,
        "espera_objetivo_min": 3,
        # Horas en que empieza un turno nuevo, por ejemplo [13] o [12, 16].
        # Si se indican, el Excel suma una hoja con la dotación por turno.
        "cambios_de_turno": None,
    },
    "salidas": {
        "carpeta_datos": "data/processed",
        "carpeta_modelos": "modelos",
        "carpeta_salidas": "outputs",
        "carpeta_figuras": "reports/figures",
    },
}


def _combinar(base: dict, cambios: dict) -> dict:
    """Combina dos diccionarios anidados; `cambios` tiene prioridad."""
    resultado = deepcopy(base)
    for clave, valor in cambios.items():
        if isinstance(valor, dict) and isinstance(resultado.get(clave), dict):
            resultado[clave] = _combinar(resultado[clave], valor)
        else:
            resultado[clave] = valor
    return resultado


def cargar_config(ruta: str | Path) -> dict:
    """Lee un YAML de configuración y lo completa con los valores por defecto.

    Las rutas relativas de la configuración se interpretan desde la raíz del
    proyecto (la carpeta que contiene `configs/`).
    """
    ruta = Path(ruta)
    with open(ruta, encoding="utf-8") as archivo:
        propia = yaml.safe_load(archivo) or {}
    config = _combinar(DEFAULTS, propia)
    config["raiz"] = str(ruta.resolve().parent.parent)
    config["id"] = ruta.stem
    validar_config(config)
    return config


def config_desde_dict(propia: dict, raiz: str | Path = ".", id_config: str = "app") -> dict:
    """Arma una configuración completa a partir de un diccionario (por ejemplo, desde la app web)."""
    config = _combinar(DEFAULTS, propia)
    config["raiz"] = str(Path(raiz).resolve())
    config["id"] = id_config
    validar_config(config)
    return config


def validar_config(config: dict) -> None:
    """Revisa los valores que, si están mal, darían errores confusos después."""
    if config["demanda"]["variable"] not in ("tickets", "unidades"):
        raise ValueError("demanda.variable debe ser 'tickets' o 'unidades'.")
    dotacion = config["dotacion"]
    if dotacion["metodo"] not in ("capacidad", "erlang_c"):
        raise ValueError("dotacion.metodo debe ser 'capacidad' o 'erlang_c'.")
    if dotacion["cuantil"] not in config["modelo"]["cuantiles"]:
        raise ValueError("dotacion.cuantil tiene que estar en modelo.cuantiles.")
    if dotacion["clientes_por_persona_hora"] <= 0:
        raise ValueError("dotacion.clientes_por_persona_hora debe ser positivo.")


def ruta_proyecto(config: dict, relativa: str) -> Path:
    """Convierte una ruta de la configuración en absoluta."""
    ruta = Path(relativa)
    return ruta if ruta.is_absolute() else Path(config["raiz"]) / ruta
