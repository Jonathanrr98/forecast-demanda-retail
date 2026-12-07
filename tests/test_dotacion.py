"""Tests de la dotación y del contrato del CSV de salida."""

import numpy as np
import pandas as pd
import pytest

from forecast_demanda import dotacion, reportes

CONFIG = {
    "metodo": "capacidad",
    "cuantil": 0.8,
    "dotacion_minima": 1,
    "clientes_por_persona_hora": 6,
    "minutos_atencion": 10,
    "nivel_servicio": 0.8,
    "espera_objetivo_min": 3,
}


def test_regla_de_capacidad_redondea_hacia_arriba_y_respeta_el_minimo():
    personas = dotacion.personas_por_capacidad([0, 0.5, 6, 6.1, 12, 13], 6, minimo=1)
    assert list(personas) == [1, 1, 1, 2, 2, 3]


def test_regla_de_capacidad_no_suma_una_persona_por_error_de_redondeo():
    assert dotacion.personas_por_capacidad([0.1 * 3 * 20], 6)[0] == 1  # 6.000000000000001 / 6


def test_minimo_mayor_a_uno():
    assert list(dotacion.personas_por_capacidad([1, 20], 6, minimo=2)) == [2, 4]


def test_erlang_c_valor_conocido():
    # Ejemplo clásico: 2 erlangs de carga con 3 agentes -> P(espera) = 4/9.
    assert dotacion.probabilidad_espera(12, 10, 3) == pytest.approx(4 / 9)


def test_erlang_c_cumple_el_nivel_de_servicio_con_la_menor_cantidad():
    n = dotacion.personas_erlang_c(12, 10, nivel_servicio=0.8, espera_objetivo_min=3)
    assert dotacion.nivel_de_servicio(12, 10, n, 3) >= 0.8
    assert dotacion.nivel_de_servicio(12, 10, n - 1, 3) < 0.8


def test_erlang_c_pide_al_menos_lo_mismo_que_la_capacidad():
    demanda = np.arange(0, 25)
    capacidad = dotacion.calcular_personas(demanda, CONFIG)
    erlang = dotacion.calcular_personas(demanda, {**CONFIG, "metodo": "erlang_c"})
    assert (erlang >= capacidad).all()


def test_costo_de_equivocarse():
    real = [6, 12, 18]  # necesarias: 1, 2, 3
    costo = dotacion.costo_de_equivocarse(real, [2, 2, 2], CONFIG)
    assert costo["horas_persona_de_mas"] == 1
    assert costo["horas_con_faltante"] == 1
    assert costo["horas_persona_faltantes"] == 1


def test_contrato_del_csv(tmp_path):
    pronostico = pd.DataFrame(
        {
            "sucursal": ["principal", "principal"],
            "fecha": pd.to_datetime(["2011-12-05", "2011-12-05"]),
            "hora": [9, 8],
            "demanda_p50": [7.64, 5.55],
            "demanda_p80": [9.41, 7.33],
            "personas_sugeridas": [2, 2],
            "metodo": ["gradient_boosting", "gradient_boosting"],
            "otra_columna": [1, 2],
        }
    )
    ruta = reportes.escribir_csv(pronostico, tmp_path / "dotacion_sugerida.csv")
    leido = pd.read_csv(ruta)
    assert list(leido.columns) == reportes.COLUMNAS_CSV
    assert list(leido["hora"]) == [8, 9]  # ordenado por hora
    assert leido.loc[0, "fecha"] == "2011-12-05"
    assert leido.loc[1, "demanda_p50"] == 7.6
    assert leido["personas_sugeridas"].dtype.kind == "i"


def test_dotacion_fija_equivalente_cubre_igual_o_mejor():
    from forecast_demanda.dotacion import dotacion_fija_equivalente

    config = {"metodo": "capacidad", "clientes_por_persona_hora": 5, "dotacion_minima": 1}
    real = np.array([2, 4, 12, 18, 9, 3])  # necesarias: 1, 1, 3, 4, 2, 1
    sugeridas = np.array([1, 1, 3, 3, 2, 1])  # queda corta 1 de 6 horas
    resultado = dotacion_fija_equivalente(real, sugeridas, config)
    # Con 3 fijas queda corta 1 hora (la de 18), igual que el plan.
    assert resultado["personas_fijas"] == 3
    assert resultado["fija"]["horas_persona_sugeridas"] == 18
    assert resultado["plan"]["horas_persona_sugeridas"] == 11


def test_dotacion_por_turno_usa_la_hora_mas_exigente():
    tabla = pd.DataFrame(
        {
            "sucursal": "principal",
            "fecha": "2024-03-04",
            "hora": [9, 10, 11, 12, 13, 14],
            "personas_sugeridas": [1, 2, 3, 2, 1, 1],
        }
    )
    turnos = reportes.dotacion_por_turno(tabla, [12])
    assert list(turnos["horario"]) == ["09:00 a 12:00", "12:00 a 15:00"]
    assert list(turnos["personas"]) == [3, 2]
    assert list(turnos["horas_persona_turno"]) == [9, 6]
    assert list(turnos["horas_persona_por_hora"]) == [6, 4]
    assert reportes.cambios_de_turno_por_defecto(tabla) == [12]
