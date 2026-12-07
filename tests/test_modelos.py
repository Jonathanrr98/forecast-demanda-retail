"""Tests de las variables, los modelos y las métricas."""

import numpy as np
import pandas as pd

from forecast_demanda import evaluacion, features, modelos


def serie_sintetica(semanas: int = 12, semilla: int = 0) -> pd.DataFrame:
    """Serie horaria con horario de 9 a 17 de lunes a viernes."""
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("2011-01-03", periods=semanas * 168, freq="h")
    serie = pd.DataFrame({"sucursal": "principal", "fecha_hora": fechas})
    serie["fecha"] = serie["fecha_hora"].dt.normalize()
    serie["hora"] = serie["fecha_hora"].dt.hour
    serie["dia_semana"] = serie["fecha_hora"].dt.day_of_week
    serie["abierto"] = serie["hora"].between(9, 16) & (serie["dia_semana"] < 5)
    serie["cerrado"] = False
    serie["tickets"] = np.where(serie["abierto"], rng.poisson(5 + serie["hora"] % 4), 0)
    return serie


def test_sin_fugas_cambiar_la_semana_pronosticada_no_cambia_sus_variables():
    serie = serie_sintetica()
    semana_objetivo = pd.Timestamp("2011-03-07")
    original = features.agregar_features(serie)

    alterada = serie.copy()
    en_semana = (alterada["fecha_hora"] >= semana_objetivo) & (
        alterada["fecha_hora"] < semana_objetivo + pd.Timedelta(days=7)
    )
    alterada.loc[en_semana, "tickets"] = 999
    cambiada = features.agregar_features(alterada)

    filas = original["semana"] == semana_objetivo
    pd.testing.assert_frame_equal(
        original.loc[filas, features.FEATURES].reset_index(drop=True),
        cambiada.loc[filas, features.FEATURES].reset_index(drop=True),
    )


def test_horas_cerradas_no_aportan_rezagos():
    serie = serie_sintetica()
    tabla = features.agregar_features(serie)
    # El rezago de una hora abierta apunta a la misma hora de la semana
    # anterior, que también estuvo abierta.
    fila = tabla[(tabla["fecha_hora"] == pd.Timestamp("2011-01-17 10:00"))].iloc[0]
    hace_una_semana = tabla[tabla["fecha_hora"] == pd.Timestamp("2011-01-10 10:00")].iloc[0]
    assert fila["lag_1sem"] == hace_una_semana["tickets"]
    # Las horas cerradas tienen y vacío.
    assert tabla.loc[~tabla["abierto"], "y"].isna().all()


def test_naive_estacional_usa_semana_anterior_y_si_falta_la_previa():
    datos = pd.DataFrame({"lag_1sem": [4.0, np.nan], "lag_2sem": [7.0, 6.0], "prom_4sem": [5.0, 5.0]})
    assert list(modelos.pronostico_naive_estacional(datos)) == [4.0, 6.0]


def test_modelo_cuantiles_no_cruza_cuantiles_ni_da_negativos():
    tabla = features.agregar_features(serie_sintetica(semanas=12))
    datos = tabla[features.filas_modelables(tabla)]
    modelo = modelos.ModeloCuantiles([0.5, 0.8], semilla=1).fit(datos)
    pronostico = modelo.predict(datos)
    assert (pronostico["p80"] >= pronostico["p50"]).all()
    assert (pronostico["p50"] >= 0).all()


def test_metricas():
    real = pd.Series([10, 0, 5])
    pronostico = pd.Series([8, 1, 5])
    assert evaluacion.mae(real, pronostico) == 1.0
    assert evaluacion.wape(real, pronostico) == 3 / 15
    assert evaluacion.cobertura(real, pd.Series([12, 0, 4])) == 2 / 3


def test_backtest_entrena_solo_con_el_pasado():
    tabla = features.agregar_features(serie_sintetica(semanas=12))
    config = {"cuantiles": [0.5, 0.8], "semanas_prueba": 2, "semilla": 0}
    resultados = evaluacion.backtest(tabla, config)
    assert resultados["semana"].nunique() == 2
    assert {"gradient_boosting_p80", "promedio_4sem_p50"} <= set(resultados.columns)


def test_pronostico_de_semanas_posteriores_completa_las_intermedias():
    from forecast_demanda import datos, pronostico
    from forecast_demanda.config import config_desde_dict

    # Diez semanas de lunes a viernes, de 9 a 12, con 4 clientes por hora.
    horas = pd.date_range("2024-01-01", "2024-03-10 23:00", freq="h")
    horas = horas[(horas.day_of_week < 5) & (horas.hour >= 9) & (horas.hour < 12)]
    agregado = pd.DataFrame({"sucursal": "principal", "fecha_hora": horas, "tickets": 4, "unidades": 4})
    config = config_desde_dict({"calendario": {"pais_feriados": None}}, ".")
    serie, horarios = datos.construir_serie(agregado, config["calendario"])
    artefacto = pronostico.entrenar_serie(serie, horarios, config)  # poca historia: promedio de 4 semanas

    siguiente = pronostico.pronosticar_serie(artefacto, serie, config)
    dos_despues = pronostico.pronosticar_serie(artefacto, serie, config, siguiente["fecha"].min() + pd.Timedelta(weeks=2))
    assert siguiente["fecha"].min() == pd.Timestamp("2024-03-11")
    assert len(dos_despues) == 15
    assert dos_despues["demanda_p50"].notna().all()
    assert np.allclose(dos_despues["demanda_p50"], 4)
