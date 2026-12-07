import pandas as pd
import pytest

from forecast_demanda import productos


def _ventas() -> pd.DataFrame:
    """Tickets de prueba: cafés a la mañana, medialunas con café, pan a la tarde."""
    filas = []
    ticket = 0
    for dia in pd.date_range("2026-01-05", periods=56, freq="D"):
        for _ in range(3):
            ticket += 1
            filas += [(dia + pd.Timedelta(hours=8), ticket, "Café", 1), (dia + pd.Timedelta(hours=8), ticket, "Medialuna", 2)]
        ticket += 1
        filas.append((dia + pd.Timedelta(hours=18), ticket, "Pan flauta", 1))
    crudo = pd.DataFrame(filas, columns=["Fecha", "Ticket", "Producto", "Cantidad"])
    crudo["Fecha"] = crudo["Fecha"].dt.strftime("%d/%m/%Y %H:%M")
    return productos.preparar(
        crudo, {"fecha_hora": "Fecha", "ticket_id": "Ticket", "producto": "Producto", "cantidad": "Cantidad"}, "%d/%m/%Y %H:%M"
    )


def test_familias_por_palabras():
    assert productos.familia_por_palabras("Café con leche") == "Bebidas"
    assert productos.familia_por_palabras("JUMBO BAG RED") == "Bolsas"
    # "teacup" no es té, y "bread bin" es un recipiente, no pan.
    assert productos.familia_por_palabras("GREEN TEACUP AND SAUCER") == "Cocina y vajilla"
    assert productos.familia_por_palabras("BREAD BIN IVORY") == "Cocina y vajilla"
    assert productos.familia_por_palabras("Tornillos") == productos.SIN_FAMILIA


def test_ranking_franja_y_pares():
    ventas = productos.con_familias(_ventas(), productos.tabla_familias(_ventas()))
    ranking = productos.ranking(ventas, "producto", "cantidad")
    assert ranking.iloc[0]["producto"] == "Medialuna"
    assert ranking["parte"].sum() == pytest.approx(1.0)
    medialunas = ventas[ventas["producto"] == "Medialuna"]
    assert productos.franja_principal(medialunas, largo=1) == (8, 9)
    juntos = productos.pares(ventas)
    assert len(juntos) == 1
    assert set(juntos.iloc[0][["producto_a", "producto_b"]]) == {"Café", "Medialuna"}
    assert juntos.iloc[0]["de_los_tickets_con_a"] == pytest.approx(1.0)


def test_filtrar_por_dia_y_franja():
    ventas = productos.con_familias(_ventas(), productos.tabla_familias(_ventas()))
    tarde = productos.filtrar(ventas, dias=[0], horas=(17, 20))
    assert set(tarde["producto"]) == {"Pan flauta"} and set(tarde["dia_semana"]) == {0}


def test_suben_y_bajan():
    ventas = productos.con_familias(_ventas(), productos.tabla_familias(_ventas()))
    # Duplicar el pan de las últimas 4 semanas.
    extra = ventas[(ventas["producto"] == "Pan flauta") & (ventas["fecha"] > ventas["fecha"].max() - pd.Timedelta(days=28))]
    suben, bajan = productos.suben_y_bajan(pd.concat([ventas, extra]), minimo=1)
    assert suben.iloc[0]["producto"] == "Pan flauta" and suben.iloc[0]["cambio"] == pytest.approx(1.0)
    assert bajan.empty


def test_pronostico_por_familia_solo_si_le_gana_al_baseline():
    ventas = productos.con_familias(_ventas(), productos.tabla_familias(_ventas()))
    resultado = productos.pronostico_familias(ventas, semanas_prueba=4)
    # Ventas idénticas todas las semanas: los dos métodos aciertan y el promedio no le gana.
    assert resultado["error_baseline"] == pytest.approx(0) and not resultado["usar"]
    assert resultado["semana"] == pd.Timestamp("2026-03-02")
