import pandas as pd
from openpyxl import load_workbook

from forecast_demanda import reportes


def _plan() -> pd.DataFrame:
    filas = [
        {"sucursal": "centro", "fecha": f"2026-03-{9 + d:02d}", "hora": h, "demanda_p50": 5.0 * p, "demanda_p80": 6.0 * p,
         "personas_sugeridas": p, "metodo": "gradient_boosting", "evento": "⚽ Partido" if (d, h) == (5, 18) else ""}
        for d in range(7)
        for h, p in ((9, 1), (18, 3))
    ]
    return pd.DataFrame(filas)


def test_excel_imprimible(tmp_path):
    ruta = reportes.escribir_excel(
        _plan(), tmp_path / "plan.xlsx", "Plan", [13], 0.8, "clientes", {pd.Timestamp("2026-03-14"): ["🎉 Feriado"]}
    )
    libro = load_workbook(ruta)
    assert libro.sheetnames[:3] == ["Semana", "Resumen", "Turnos"]
    assert len(libro.sheetnames) == 3 + 7  # una hoja por día
    semana = libro["Semana"]
    assert semana.page_setup.orientation == "landscape"
    # La grilla empieza en la fila 5: el sábado 14/03 lleva el ícono del feriado y el del partido a las 18 h.
    sabado = [c.value for c in semana[10]]
    assert sabado[0] == "Sábado 14/03 🎉" and "3 ⚽" in sabado
    # Las celdas con más personas son más oscuras que las de menos.
    lunes = semana[5]
    assert lunes[1].fill.start_color.rgb != lunes[-1].fill.start_color.rgb
    assert libro["Resumen"]["A3"].value == "Sucursal"
