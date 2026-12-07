"""Tests de las frases en lenguaje simple."""

import pandas as pd

from forecast_demanda.resumen import frase_intercambio, resumen_de_la_semana


def plan_de_ejemplo() -> pd.DataFrame:
    filas = []
    # Lunes 4 tranquilo, sábado 9 cargado de 17 a 20 h.
    for hora, personas, demanda in [(16, 2, 8), (17, 4, 20), (18, 4, 22), (19, 4, 21), (20, 2, 9)]:
        filas.append({"fecha": "2024-03-09", "hora": hora, "personas_sugeridas": personas, "demanda_p50": demanda})
    for hora in (16, 17, 18):
        filas.append({"fecha": "2024-03-04", "hora": hora, "personas_sugeridas": 1, "demanda_p50": 3})
    return pd.DataFrame(filas)


def test_resumen_nombra_el_dia_pico_y_su_franja():
    frases = resumen_de_la_semana(plan_de_ejemplo(), "clientes")
    assert frases[0] == "La semana que viene, el día más cargado es el sábado, con unos 80 clientes."
    assert frases[1] == "Ese día, entre las 17 y las 20 h conviene tener 4 personas. El resto del día alcanza con 2."
    assert frases[2] == "El día más tranquilo es el lunes, con unos 9 clientes."


def test_frase_intercambio_explica_lo_que_se_cede():
    frase = frase_intercambio(1448, 1770, 0.076, 0.047, 3)
    assert frase == (
        "Este plan usa un 18 % menos de horas de trabajo que poner 3 personas todo el día, "
        "a cambio de 3 puntos más de horas cortas de personal (8 % contra 5 %)."
    )
