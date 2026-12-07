"""Compara el modelo con y sin las variables de feriados y fechas comerciales.

Se usa una prueba con semanas pasadas más larga que la habitual (más semanas
de prueba), para que entren varios feriados y fechas comerciales: con 8 o 10
semanas casi no aparecen y la comparación no diría nada.

Uso:
    python scripts/comparar_fechas_especiales.py
Escribe outputs/comparacion_fechas_especiales.csv.
"""

import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from forecast_demanda import evaluacion, features, pronostico  # noqa: E402
from forecast_demanda.config import cargar_config  # noqa: E402
from forecast_demanda.fechas_especiales import VARIABLES_COMERCIALES, VARIABLES_FERIADO  # noqa: E402

DEMOS = {
    "Tienda online (UCI)": ("configs/demo_uci.yaml", 52),
    "Panadería (Edimburgo)": ("configs/panaderia_edimburgo.yaml", 16),
}
VARIANTES = {
    "Sin fechas especiales (modelo anterior)": {"feriados": False, "comerciales": []},
    "Con feriados": {"feriados": True, "comerciales": []},
    "Con feriados y fechas comerciales": {"feriados": True, "comerciales": "auto"},
}


def comparar(ruta: str, semanas: int) -> pd.DataFrame:
    config = cargar_config(RAIZ / ruta)
    serie, _ = pronostico.preparar_serie(config)
    filas = []
    for nombre, fechas in VARIANTES.items():
        variante = deepcopy(config)
        variante["fechas_especiales"] = {**variante.get("fechas_especiales", {}), **fechas}
        variante["modelo"].update({"semanas_prueba": semanas, "cuantiles": [0.5]})
        tabla = pronostico._con_features(serie, variante)
        columnas = features.columnas_modelo(variante)
        resultado = evaluacion.backtest(tabla, variante["modelo"], ["gradient_boosting"], columnas)
        # Las horas "especiales" se definen igual para todas las variantes,
        # con todas las marcas posibles, para comparar sobre las mismas horas.
        marcas = pronostico._con_features(serie, {**config, "fechas_especiales": {"comerciales": VARIABLES_COMERCIALES}})
        marcas = marcas.set_index(["sucursal", "fecha_hora"])
        clave = pd.MultiIndex.from_frame(resultado[["sucursal", "fecha_hora"]])
        especiales = [v for v in VARIABLES_FERIADO + VARIABLES_COMERCIALES if v != "dia_cobro"]
        es_feriado = marcas.loc[clave, VARIABLES_FERIADO].max(axis=1).to_numpy() == 1
        es_especial = marcas.loc[clave, especiales].max(axis=1).to_numpy() == 1
        p50 = resultado["gradient_boosting_p50"]
        filas.append(
            {
                "variante": nombre,
                "semanas_prueba": resultado["semana"].nunique(),
                "wape_total": evaluacion.wape(resultado["real"], p50),
                "wape_feriados_y_cercanos": evaluacion.wape(resultado["real"][es_feriado], p50[es_feriado]),
                "horas_feriados_y_cercanos": int(es_feriado.sum()),
                "wape_fechas_especiales": evaluacion.wape(resultado["real"][es_especial], p50[es_especial]),
                "horas_fechas_especiales": int(es_especial.sum()),
            }
        )
    return pd.DataFrame(filas)


def main() -> None:
    tablas = []
    for demo, (ruta, semanas) in DEMOS.items():
        tabla = comparar(ruta, semanas)
        tabla.insert(0, "demo", demo)
        tablas.append(tabla)
        print(tabla.round(3).to_string(index=False))
    salida = RAIZ / "outputs" / "comparacion_fechas_especiales.csv"
    pd.concat(tablas, ignore_index=True).to_csv(salida, index=False)
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()
