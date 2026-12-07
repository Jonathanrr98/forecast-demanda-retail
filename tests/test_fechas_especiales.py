import pandas as pd

from forecast_demanda import fechas_especiales, features


def _dias(desde: str, hasta: str, feriados: tuple[str, ...] = ()) -> pd.DataFrame:
    fechas = pd.date_range(desde, hasta, freq="D")
    return pd.DataFrame(
        {"fecha": fechas, "feriado": fechas.isin(pd.to_datetime(list(feriados))), "cerrado": False}
    )


def test_feriado_vispera_y_dia_posterior():
    tabla = fechas_especiales.marcar(_dias("2025-05-15", "2025-05-21", ("2025-05-18",)), None, None)
    marcados = tabla.set_index(tabla["fecha"].dt.day)
    assert marcados.loc[18, "feriado"] == 1
    assert marcados.loc[17, "vispera_feriado"] == 1
    assert marcados.loc[19, "dia_despues_feriado"] == 1
    assert marcados[["feriado", "vispera_feriado", "dia_despues_feriado"]].sum().sum() == 3


def test_vispera_de_un_feriado_de_la_semana_siguiente():
    # El 1/1/2026 es feriado en Uruguay: el 31/12 es víspera aunque el 1/1
    # no esté en la tabla.
    tabla = fechas_especiales.marcar(_dias("2025-12-29", "2025-12-31"), None, "UY")
    assert tabla["vispera_feriado"].tolist() == [0, 0, 1]


def test_dia_de_la_madre_segun_el_pais():
    # Uruguay: segundo domingo de mayo (11/5/2025).
    uy = fechas_especiales.marcar(_dias("2025-05-01", "2025-05-31"), None, "UY")
    semana = uy.loc[uy["semana_dia_madre"] == 1, "fecha"]
    assert semana.max() == pd.Timestamp("2025-05-11") and len(semana) == 7
    # Reino Unido: Mothering Sunday, tres semanas antes de Pascua (26/3/2017).
    gb = fechas_especiales.marcar(_dias("2017-03-01", "2017-03-31"), None, "GB")
    assert gb.loc[gb["semana_dia_madre"] == 1, "fecha"].max() == pd.Timestamp("2017-03-26")


def test_variables_activas_por_pais_y_configuracion():
    assert "aguinaldo" in fechas_especiales.variables_activas(None, "UY")
    assert "aguinaldo" not in fechas_especiales.variables_activas(None, "GB")
    assert fechas_especiales.variables_activas({"feriados": False, "comerciales": []}, "UY") == []
    solo_cobro = fechas_especiales.variables_activas({"comerciales": ["dia_cobro"]}, "UY")
    assert solo_cobro == ["feriado", "vispera_feriado", "dia_despues_feriado", "dia_cobro"]


def test_sin_fechas_especiales_queda_el_modelo_original():
    config = {"calendario": {"pais_feriados": "UY"}, "fechas_especiales": {"feriados": False, "comerciales": []}}
    assert features.columnas_modelo(config) == features.FEATURES
    con = features.columnas_modelo({"calendario": {"pais_feriados": "UY"}})
    assert "feriado_cerca" not in con and "vispera_feriado" in con


def test_dias_de_cobro_configurables():
    tabla = fechas_especiales.marcar(_dias("2025-03-01", "2025-03-31"), {"dias_cobro": [28, 31]}, None)
    assert tabla.loc[tabla["dia_cobro"] == 1, "fecha"].dt.day.tolist() == [28, 29, 30, 31]
