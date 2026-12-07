import numpy as np
import pandas as pd
import pytest

from forecast_demanda import eventos


def test_leer_impacto():
    assert eventos.leer_impacto("algo más") == 0.15
    assert eventos.leer_impacto("+20 %") == pytest.approx(0.20)
    assert eventos.leer_impacto("-10%") == pytest.approx(-0.10)
    assert eventos.leer_impacto("") is None
    assert eventos.leer_impacto(np.nan) is None
    with pytest.raises(ValueError):
        eventos.leer_impacto("muchísimo")


def test_normalizar_descarta_filas_vacias_y_completa():
    crudo = pd.DataFrame(
        {
            "fecha": ["2026-03-14", None],
            "hora_inicio": [18, None],
            "hora_fin": [None, None],
            "nombre": [None, None],
            "tipo": ["Partido", None],
            "impacto": ["mucho más", None],
        }
    )
    tabla = eventos.normalizar(crudo)
    assert len(tabla) == 1
    fila = tabla.iloc[0]
    assert fila["hora_fin"] == 24 and fila["tipo"] == "partido" and fila["nombre"] == "partido"
    assert fila["efecto_manual"] == 0.40


def _tabla_historia() -> pd.DataFrame:
    """Cuatro sábados de 10 clientes por hora; en dos hubo partido de 18 a 20 con 15."""
    horas = pd.date_range("2026-02-07 10:00", periods=12, freq="h")
    filas = []
    for semana in range(4):
        for fecha_hora in horas + pd.Timedelta(weeks=semana):
            partido = semana in (1, 3) and 18 <= fecha_hora.hour < 20
            filas.append({"fecha_hora": fecha_hora, "y": 15.0 if partido else 10.0, "prom_4sem": 10.0})
    tabla = pd.DataFrame(filas)
    tabla["fecha"] = tabla["fecha_hora"].dt.normalize()
    tabla["hora"] = tabla["fecha_hora"].dt.hour
    tabla["abierto"] = True
    return tabla


def _eventos(*filas) -> pd.DataFrame:
    return eventos.normalizar(pd.DataFrame(list(filas), columns=eventos.COLUMNAS))


def test_efecto_medido_en_el_historial():
    lista = _eventos(
        ["2026-02-14", 18, 20, "Partido A", "partido", None],
        ["2026-02-28", 18, 20, "Partido B", "partido", None],
        ["2026-03-07", 18, 20, "Partido C", "partido", "-50 %"],
    )
    ajustes = eventos.ajustes_de_la_semana(lista, _tabla_historia(), pd.Timestamp("2026-03-02"))
    assert len(ajustes) == 1
    fila = ajustes.iloc[0]
    # Con historia de 2 días se mide (+50 %) y se ignora el impacto manual.
    assert fila["origen"] == "medido" and fila["dias_medidos"] == 2
    assert fila["efecto"] == pytest.approx(0.5)


def test_sin_historia_usa_el_ajuste_manual():
    lista = _eventos(["2026-03-07", 18, 20, "Feria", "feria", "algo más"])
    ajustes = eventos.ajustes_de_la_semana(lista, _tabla_historia(), pd.Timestamp("2026-03-02"))
    assert ajustes.iloc[0]["origen"] == "manual"
    pronostico = pd.DataFrame(
        {"fecha": pd.Timestamp("2026-03-07"), "hora": [17, 18, 19, 20], "demanda_p50": 10.0, "demanda_p80": 12.0}
    )
    ajustado = eventos.aplicar(pronostico, ajustes, ["demanda_p50", "demanda_p80"])
    assert ajustado["demanda_p50"].tolist() == pytest.approx([10.0, 11.5, 11.5, 10.0])
    assert ajustado["evento"].tolist() == ["", "🎪 Feria", "🎪 Feria", ""]
    frase = eventos.frase(ajustes.iloc[0], "clientes", ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"])
    assert "15 % más clientes entre las 18 y las 20 h" in frase and "ajuste manual" in frase
