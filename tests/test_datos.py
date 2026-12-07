"""Tests de la limpieza, el formato estándar y la agregación por hora."""

import pandas as pd
import pytest

from forecast_demanda import calendario, datos
from forecast_demanda.adaptadores import csv_generico, uci
from forecast_demanda.esquema import validar_transacciones

CONFIG_CALENDARIO = {
    "horario": {"lunes": [9, 12], "martes": [9, 12]},
    "umbral_horario": 0.5,
    "umbral_dia_abierto": 0.5,
    "pais_feriados": None,
    "dias_cerrados": [],
}


def test_limpieza_uci_quita_cancelaciones_cantidades_y_precios():
    crudo = pd.DataFrame(
        {
            "Invoice": ["1", "C2", "3", "4", "5"],
            "Quantity": [2, -2, 0, 3, 1],
            "Price": [1.0, 1.0, 1.0, 0.0, 2.5],
            "InvoiceDate": pd.to_datetime(["2011-01-03 10:00"] * 5),
        }
    )
    limpio, reporte = uci.limpiar(crudo)
    assert list(limpio["ticket_id"]) == ["1", "5"]
    assert reporte["cancelaciones"] == 1
    assert reporte["cantidad_no_positiva"] == 2  # la cancelación y la cantidad 0
    assert reporte["precio_no_positivo"] == 1
    assert reporte["filas_finales"] == 2


def test_validar_exige_columnas_obligatorias():
    with pytest.raises(ValueError, match="ticket_id"):
        validar_transacciones(pd.DataFrame({"fecha_hora": ["2011-01-03 10:00"]}))


def test_validar_completa_columnas_opcionales():
    df = validar_transacciones(
        pd.DataFrame({"fecha_hora": ["2011-01-03 10:00"], "ticket_id": [7]})
    )
    assert df.loc[0, "sucursal"] == "principal"
    assert df.loc[0, "unidades"] == 1
    assert df.loc[0, "ticket_id"] == "7"


def test_csv_generico_une_fecha_y_hora_y_quita_devoluciones():
    crudo = pd.DataFrame(
        {
            "dia": ["2021-01-02", "2021-01-02"],
            "momento": ["08:38", "09:14"],
            "ticket": [150040, 150041],
            "cant": [1, -1],
        }
    )
    columnas = {"fecha": "dia", "hora": "momento", "ticket_id": "ticket", "unidades": "cant"}
    df = csv_generico.convertir(crudo, columnas)
    assert len(df) == 1
    assert df.loc[0, "fecha_hora"] == pd.Timestamp("2021-01-02 08:38")


def test_agregar_cuenta_cada_ticket_una_vez():
    transacciones = validar_transacciones(
        pd.DataFrame(
            {
                "fecha_hora": ["2011-01-03 09:05", "2011-01-03 09:05", "2011-01-03 09:50", "2011-01-03 11:10"],
                "ticket_id": ["A", "A", "B", "C"],
                "unidades": [2, 3, 1, 4],
            }
        )
    )
    agregado = datos.agregar_por_hora(transacciones)
    nueve = agregado[agregado["fecha_hora"] == pd.Timestamp("2011-01-03 09:00")].iloc[0]
    assert nueve["tickets"] == 2  # A (dos líneas) y B
    assert nueve["unidades"] == 6


def test_serie_completa_horas_sin_ventas_con_cero_y_marca_cierres():
    # Lunes 3 y martes 4 de enero de 2011 con ventas; lunes 10 sin ventas.
    agregado = pd.DataFrame(
        {
            "sucursal": "principal",
            "fecha_hora": pd.to_datetime(["2011-01-03 09:00", "2011-01-04 11:00", "2011-01-11 10:00"]),
            "tickets": [3, 1, 2],
            "unidades": [5, 1, 2],
        }
    )
    serie, _ = datos.construir_serie(agregado, CONFIG_CALENDARIO)
    abiertas = serie[serie["abierto"]]

    # La hora de las 10 del lunes 3 no tuvo ventas: aparece con 0.
    diez = abiertas[abiertas["fecha_hora"] == pd.Timestamp("2011-01-03 10:00")]
    assert diez["tickets"].item() == 0

    # El lunes 10 no tuvo ventas en todo el horario: se marca cerrado.
    lunes_10 = serie[serie["fecha"] == pd.Timestamp("2011-01-10")]
    assert lunes_10["cerrado"].all()
    assert not lunes_10["abierto"].any()

    # Fuera del horario (miércoles) no se modela.
    assert not serie.loc[serie["dia_semana"] == 2, "abierto"].any()


def test_detectar_horario_ignora_dias_y_horas_esporadicos():
    filas = []
    for semana in range(10):
        lunes = pd.Timestamp("2011-01-03") + pd.Timedelta(weeks=semana)
        for hora in (9, 10, 11):
            filas.append((lunes + pd.Timedelta(hours=hora), 2))
    filas.append((pd.Timestamp("2011-01-03 20:00"), 1))  # una venta suelta tarde
    filas.append((pd.Timestamp("2011-01-08 10:00"), 1))  # un solo sábado
    agregado = pd.DataFrame(filas, columns=["fecha_hora", "tickets"])

    horario = calendario.detectar_horario(agregado)
    assert horario[0] == [9, 10, 11]
    assert horario[5] == []


def test_horario_desde_config():
    horario = calendario.horario_desde_config({"Lunes": [8, 11]})
    assert horario[0] == [8, 9, 10]
    assert horario[6] == []


def test_feriados_cierran_solo_si_la_configuracion_lo_indica():
    grilla = pd.DataFrame({"fecha_hora": pd.date_range("2011-12-26 09:00", periods=2, freq="D")})
    horario = {dia: [9] for dia in range(7)}
    feriado = {pd.Timestamp("2011-12-26")}
    cierra = calendario.marcar_calendario(grilla, horario, feriado, cierra_en_feriados=True)
    abre = calendario.marcar_calendario(grilla, horario, feriado, cierra_en_feriados=False)
    assert list(cierra["cerrado"]) == [True, False]
    assert list(abre["cerrado"]) == [False, False]
    assert list(abre["feriado"]) == [True, False]


def test_feriados_regionales_de_escocia():
    escocia = calendario.feriados("GB", [2016], subdivision="SCT")
    assert pd.Timestamp("2016-11-30") in escocia  # San Andrés
    assert pd.Timestamp("2016-11-30") not in calendario.feriados("GB", [2016])


def test_csv_generico_asume_dia_antes_que_mes_y_lee_iso():
    crudo = pd.DataFrame(
        {"cuando": ["01/02/2024 09:15", "2024-02-01 10:30"], "ticket": [1, 2]}
    )
    df = csv_generico.convertir(crudo, {"fecha_hora": "cuando", "ticket_id": "ticket"})
    assert list(df["fecha_hora"]) == [pd.Timestamp("2024-02-01 09:15"), pd.Timestamp("2024-02-01 10:30")]


def test_csv_generico_sin_ticket_cuenta_cada_fila_y_descarta_fechas_ilegibles():
    crudo = pd.DataFrame({"cuando": ["2024-02-01 09:15", "no es fecha", "2024-02-01 09:40"]})
    informe = {}
    df = csv_generico.convertir(crudo, {"fecha_hora": "cuando"}, informe=informe)
    assert len(df) == 2
    assert df["ticket_id"].nunique() == 2
    assert informe == {"filas_leidas": 3, "fecha_ilegible": 1}


def test_csv_generico_acepta_fechas_ya_leidas_desde_excel():
    import datetime as dt

    crudo = pd.DataFrame(
        {"dia": pd.to_datetime(["2024-02-01", "2024-02-02"]), "hora": [dt.time(9, 15), dt.time(18, 5)], "t": [1, 2]}
    )
    df = csv_generico.convertir(crudo, {"fecha": "dia", "hora": "hora", "ticket_id": "t"})
    assert list(df["fecha_hora"]) == [pd.Timestamp("2024-02-01 09:15"), pd.Timestamp("2024-02-02 18:05")]


def test_totales_por_hora_suma_por_franja_y_descarta_cantidades_invalidas():
    crudo = pd.DataFrame(
        {
            "hora": ["2024-02-01 09:00", "2024-02-01 09:30", "2024-02-01 10:00", "2024-02-01 11:00"],
            "clientes": [4, 3, "x", 5],
        }
    )
    informe = {}
    agregado = csv_generico.totales_por_hora(crudo, {"fecha_hora": "hora", "cantidad": "clientes"}, informe=informe)
    assert list(agregado["tickets"]) == [7, 5]
    assert list(agregado.columns) == ["sucursal", "fecha_hora", "tickets", "unidades"]
    assert informe["cantidad_invalida"] == 1


def test_configuracion_de_totales_por_hora_se_carga_desde_archivo(tmp_path):
    from forecast_demanda.adaptadores import cargar_agregado
    from forecast_demanda.config import config_desde_dict

    (tmp_path / "totales.csv").write_text("Día y hora;Clientes\n01/02/2024 09:00;5\n01/02/2024 10:00;7\n", encoding="latin-1")
    config = config_desde_dict(
        {
            "fuente": {
                "adaptador": "csv_generico",
                "tipo": "totales_por_hora",
                "ruta": "totales.csv",
                "separador": "auto",
                "columnas": {"fecha_hora": "Día y hora", "cantidad": "Clientes"},
            }
        },
        tmp_path,
    )
    agregado = cargar_agregado(config)
    assert list(agregado["tickets"]) == [5, 7]
    assert agregado["fecha_hora"].iloc[0] == pd.Timestamp("2024-02-01 09:00")
