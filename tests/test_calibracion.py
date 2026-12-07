"""Tests de la calibración conformal de los cuantiles superiores."""

import numpy as np
import pandas as pd

from forecast_demanda import calibracion


def backtest_con_p80_corto(semanas: int = 8, semilla: int = 0) -> pd.DataFrame:
    """Demanda Poisson de media 10 y un P80 que en realidad es la mediana: cubre ~50 %."""
    rng = np.random.default_rng(semilla)
    filas = []
    for i in range(semanas):
        semana = pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=i)
        for _ in range(60):
            filas.append({"sucursal": "principal", "semana": semana, "real": rng.poisson(10),
                          "m_p50": 10.0, "m_p80": 10.0, "m_p90": 11.0})
    return pd.DataFrame(filas)


def test_calibrar_acerca_la_cobertura_a_lo_prometido():
    _, cobertura = calibracion.calibrar_backtest(backtest_con_p80_corto(), ["m"], [0.5, 0.8, 0.9])
    p80 = cobertura[cobertura["cuantil"] == 0.8].iloc[0]
    assert p80["cobertura_antes"] < 0.65
    assert 0.75 <= p80["cobertura_despues"] <= 0.9


def test_cada_semana_se_calibra_solo_con_las_anteriores():
    backtest = backtest_con_p80_corto(semanas=3)
    # Si la última semana se usara para calibrarse a sí misma, cambiar su demanda cambiaría su ajuste.
    otra = backtest.copy()
    ultima = otra["semana"] == otra["semana"].max()
    otra.loc[ultima, "real"] = 100
    a, _ = calibracion.calibrar_backtest(backtest, ["m"], [0.5, 0.8])
    b, _ = calibracion.calibrar_backtest(otra, ["m"], [0.5, 0.8])
    assert np.allclose(a.loc[ultima, "m_p80"], b.loc[ultima, "m_p80"])
    # Las dos primeras semanas no tienen con qué calibrarse y quedan igual.
    primeras = backtest["semana"] < backtest["semana"].min() + pd.Timedelta(weeks=2)
    assert np.allclose(a.loc[primeras, "m_p80"], backtest.loc[primeras, "m_p80"])


def test_los_cuantiles_calibrados_no_se_cruzan_ni_bajan_del_p50():
    calibrado, _ = calibracion.calibrar_backtest(backtest_con_p80_corto(), ["m"], [0.5, 0.8, 0.9])
    assert (calibrado["m_p80"] >= calibrado["m_p50"]).all()
    assert (calibrado["m_p90"] >= calibrado["m_p80"]).all()


def test_aplicar_al_pronostico_respeta_el_orden():
    pronostico = pd.DataFrame({"p50": [5.0, 20.0], "p80": [6.0, 24.0], "p90": [7.0, 26.0]})
    ajustado = calibracion.aplicar_al_pronostico(pronostico, {0.8: 1.0, 0.9: -5.0})
    assert (ajustado["p80"] > pronostico["p80"]).all()
    assert (ajustado["p90"] >= ajustado["p80"]).all()
