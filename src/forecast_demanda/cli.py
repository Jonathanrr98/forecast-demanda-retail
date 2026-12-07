"""Línea de comandos: `forecast-demanda <comando> --config <archivo>`.

    forecast-demanda entrenar    --config configs/demo_uci.yaml
    forecast-demanda pronosticar --config configs/demo_uci.yaml --semana 2011-12-05
    forecast-demanda todo        --config configs/demo_uci.yaml
"""

import argparse

import pandas as pd

from forecast_demanda import fechas_especiales, pipeline, pronostico, reportes
from forecast_demanda.config import cargar_config, ruta_proyecto


def main() -> None:
    parser = argparse.ArgumentParser(prog="forecast-demanda", description=__doc__.splitlines()[0])
    comandos = parser.add_subparsers(dest="comando", required=True)

    entrenar = comandos.add_parser("entrenar", help="Evalúa los métodos, elige el mejor y lo guarda.")
    entrenar.add_argument("--config", required=True)

    pronosticar = comandos.add_parser("pronosticar", help="Pronostica una semana con el modelo guardado.")
    pronosticar.add_argument("--config", required=True)
    pronosticar.add_argument("--semana", help="Lunes de la semana (AAAA-MM-DD). Por defecto, la siguiente a los datos.")

    todo = comandos.add_parser("todo", help="Entrena, pronostica y genera reportes y gráficos.")
    todo.add_argument("--config", required=True)
    todo.add_argument("--semana")

    argumentos = parser.parse_args()
    if argumentos.comando == "todo":
        pipeline.ejecutar(argumentos.config, argumentos.semana)
        return

    config = cargar_config(argumentos.config)
    if argumentos.comando == "entrenar":
        pronostico.entrenar(config)
    else:
        resultado = pronostico.pronosticar(config, argumentos.semana)
        salidas = ruta_proyecto(config, config["salidas"]["carpeta_salidas"])
        print(reportes.escribir_csv(resultado, salidas / "dotacion_sugerida.csv"))
        print(
            reportes.escribir_excel(
                resultado,
                salidas / "dotacion_semanal.xlsx",
                cambios_de_turno=config["dotacion"].get("cambios_de_turno"),
                cuantil=config["dotacion"]["cuantil"],
                nombre_demanda=config["demanda"]["nombre"],
                etiquetas=fechas_especiales.etiquetas_semana(pd.Timestamp(resultado["fecha"].min()), config),
            )
        )


if __name__ == "__main__":
    main()
