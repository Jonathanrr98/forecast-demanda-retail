"""De demanda pronosticada a personas por hora.

Dos métodos, a elegir en la configuración:

- capacidad: personas = max(mínimo, ceil(demanda / clientes que atiende una
  persona por hora)). Simple y fácil de explicar.
- erlang_c: el modelo clásico de colas de los centros de atención. Busca la
  menor cantidad de personas con la que al menos un `nivel_servicio` de los
  clientes espera menos de `espera_objetivo_min` minutos.
"""

import math

import numpy as np
import pandas as pd


def personas_por_capacidad(demanda, clientes_por_persona_hora: float, minimo: int = 1) -> np.ndarray:
    """Regla base: max(mínimo, ceil(demanda / capacidad))."""
    demanda = np.asarray(demanda, dtype=float)
    # El redondeo evita que 12.0000001 / 6 se convierta en 3 personas.
    necesarias = np.ceil(np.round(demanda / clientes_por_persona_hora, 6))
    return np.maximum(minimo, necesarias).astype(int)


def probabilidad_espera(llegadas_hora: float, minutos_atencion: float, personas: int) -> float:
    """Erlang C: probabilidad de que un cliente tenga que esperar."""
    carga = llegadas_hora * minutos_atencion / 60  # en "personas ocupadas"
    if personas <= carga:
        return 1.0
    # Erlang B por recurrencia (numéricamente estable) y conversión a Erlang C.
    erlang_b = 1.0
    for n in range(1, personas + 1):
        erlang_b = carga * erlang_b / (n + carga * erlang_b)
    return personas * erlang_b / (personas - carga * (1 - erlang_b))


def nivel_de_servicio(llegadas_hora: float, minutos_atencion: float, personas: int, espera_objetivo_min: float) -> float:
    """Proporción de clientes que esperan menos de `espera_objetivo_min` minutos."""
    if llegadas_hora <= 0:
        return 1.0
    carga = llegadas_hora * minutos_atencion / 60
    if personas <= carga:
        return 0.0
    espera = probabilidad_espera(llegadas_hora, minutos_atencion, personas)
    return 1 - espera * math.exp(-(personas - carga) * espera_objetivo_min / minutos_atencion)


def personas_erlang_c(
    llegadas_hora: float,
    minutos_atencion: float,
    nivel_servicio: float,
    espera_objetivo_min: float,
    minimo: int = 1,
) -> int:
    """Menor cantidad de personas que cumple el nivel de servicio."""
    personas = max(minimo, 1)
    while nivel_de_servicio(llegadas_hora, minutos_atencion, personas, espera_objetivo_min) < nivel_servicio:
        personas += 1
    return personas


def calcular_personas(demanda, config_dotacion: dict) -> np.ndarray:
    """Personas sugeridas para cada valor de demanda, según el método configurado."""
    minimo = config_dotacion["dotacion_minima"]
    if config_dotacion["metodo"] == "erlang_c":
        return np.array(
            [
                personas_erlang_c(
                    d,
                    config_dotacion["minutos_atencion"],
                    config_dotacion["nivel_servicio"],
                    config_dotacion["espera_objetivo_min"],
                    minimo,
                )
                for d in np.asarray(demanda, dtype=float)
            ],
            dtype=int,
        )
    return personas_por_capacidad(demanda, config_dotacion["clientes_por_persona_hora"], minimo)


def costo_de_equivocarse(real, sugeridas, config_dotacion: dict) -> dict:
    """Compara la dotación sugerida con la que hubiera hecho falta.

    La dotación "necesaria" se calcula con la misma regla, pero aplicada a la
    demanda real. Devuelve:
    - horas_persona_de_mas: personas sobrantes sumadas en todas las horas.
    - horas_con_faltante: cantidad de horas con menos personas de las necesarias.
    - horas_persona_faltantes: personas que faltaron, sumadas.
    """
    necesarias = calcular_personas(real, config_dotacion)
    sugeridas = np.asarray(sugeridas, dtype=int)
    diferencia = sugeridas - necesarias
    return {
        "horas_persona_sugeridas": int(sugeridas.sum()),
        "horas_persona_necesarias": int(necesarias.sum()),
        "horas_persona_de_mas": int(diferencia.clip(min=0).sum()),
        "horas_con_faltante": int((diferencia < 0).sum()),
        "horas_persona_faltantes": int((-diferencia).clip(min=0).sum()),
        "porcentaje_horas_con_faltante": float((diferencia < 0).mean()),
    }


def agregar_dotacion(pronostico: pd.DataFrame, config_dotacion: dict) -> pd.DataFrame:
    """Agrega `personas_sugeridas` usando el cuantil configurado (P80 por defecto)."""
    columna = f"p{round(config_dotacion['cuantil'] * 100)}"
    salida = pronostico.copy()
    salida["personas_sugeridas"] = calcular_personas(salida[columna], config_dotacion)
    return salida


def dotacion_fija_equivalente(real, sugeridas, config_dotacion: dict) -> dict:
    """La dotación fija más chica que deja cortas igual o menos horas que el plan.

    Sirve para comparar el plan sugerido con la alternativa habitual, poner
    siempre la misma cantidad de personas, a un nivel de servicio parecido:
    la fija nunca queda peor cubierta que el plan.
    Devuelve las personas de la dotación fija y el costo de ambos planes.
    """
    plan = costo_de_equivocarse(real, sugeridas, config_dotacion)
    necesarias = calcular_personas(real, config_dotacion)
    n = len(necesarias)
    personas = max(int(config_dotacion.get("dotacion_minima", 1)), 1)
    while True:
        fija = costo_de_equivocarse(real, np.full(n, personas), config_dotacion)
        if fija["porcentaje_horas_con_faltante"] <= plan["porcentaje_horas_con_faltante"] or personas >= necesarias.max():
            break
        personas += 1
    return {"personas_fijas": personas, "plan": plan, "fija": fija}
