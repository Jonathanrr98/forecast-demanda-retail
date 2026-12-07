"""Reproduce todo el proyecto con un solo comando.

    python -m forecast_demanda.pipeline --config configs/demo_uci.yaml

Pasos: carga y limpieza, backtesting y entrenamiento, pronóstico de la
semana siguiente, dotación (CSV y Excel) y los tres gráficos principales.
"""

import argparse

import numpy as np
import pandas as pd

from forecast_demanda import evaluacion, fechas_especiales, graficos, pronostico, reportes
from forecast_demanda.config import cargar_config, ruta_proyecto


def dia_tipico(tabla: pd.DataFrame) -> pd.Timestamp:
    """El día de lunes a viernes con la demanda total mediana de la semana."""
    habiles = tabla[pd.to_datetime(tabla["fecha"]).dt.day_of_week < 5]
    totales = habiles.groupby("fecha")["demanda_p50"].sum().sort_values()
    return pd.Timestamp(totales.index[len(totales) // 2])


def generar_figuras(config: dict, serie: pd.DataFrame, backtest: pd.DataFrame | None, resultado: pd.DataFrame) -> None:
    figuras = ruta_proyecto(config, config["salidas"]["carpeta_figuras"])
    variable = config["demanda"]["variable"]
    nombre = config["demanda"]["nombre"]
    principal = sorted(serie["sucursal"].unique())[0]

    graficos.mapa_calor(serie[serie["sucursal"] == principal], variable, ruta=figuras / "01_mapa_calor.png", nombre=nombre)

    if backtest is not None:
        del_local = backtest[backtest["sucursal"] == principal]
        metodo = "gradient_boosting"
        semana = evaluacion.semana_mediana(del_local, metodo)
        grafico = del_local[del_local["semana"] == semana].rename(
            columns={f"{metodo}_p50": "p50", f"{metodo}_p80": "p80"}
        )
        fin = semana + pd.Timedelta(days=6)
        graficos.real_vs_pronostico(
            grafico,
            titulo=f"Demanda real frente al pronóstico · semana del {semana:%d/%m} al {fin:%d/%m/%Y}",
            ruta=figuras / "02_real_vs_pronostico.png",
            nombre=nombre,
        )

    tabla = reportes.tabla_dotacion(resultado)
    tabla = tabla[tabla["sucursal"] == principal]
    dia = dia_tipico(tabla)
    del_dia = tabla[tabla["fecha"] == f"{dia:%Y-%m-%d}"]
    graficos.dotacion_dia(
        del_dia,
        titulo=f"De la demanda a las personas · {graficos.NOMBRES_DIA[dia.day_of_week]} {dia:%d/%m/%Y}",
        ruta=figuras / "03_dotacion_dia.png",
        nombre=nombre,
    )


def ejecutar(ruta_config: str, semana: str | None = None) -> dict:
    np.random.seed(42)
    config = cargar_config(ruta_config)
    print(f"== {config['nombre']} ==")

    print("1/3 Backtesting y entrenamiento")
    artefacto = pronostico.entrenar(config)
    salidas = ruta_proyecto(config, config["salidas"]["carpeta_salidas"])
    salidas.mkdir(parents=True, exist_ok=True)
    for sucursal, metricas in artefacto["metricas"].items():
        metricas.round(4).to_csv(salidas / f"metricas_backtest_{sucursal}.csv")
    if artefacto.get("calibracion") is not None:
        artefacto["calibracion"].round(4).to_csv(salidas / "calibracion_cuantiles.csv", index=False)
    for sucursal, decision in artefacto.get("fechas_especiales", {}).items():
        print(f"   [{sucursal}] fechas especiales: {'se usan' if decision['usadas'] else 'no se usan'} ({decision['motivo']})")

    print("2/3 Pronóstico y dotación")
    resultado = pronostico.pronosticar(config, semana)
    csv = reportes.escribir_csv(resultado, salidas / "dotacion_sugerida.csv")
    inicio = resultado["fecha"].min()
    excel = reportes.escribir_excel(
        resultado,
        salidas / "dotacion_semanal.xlsx",
        titulo=f"Dotación sugerida · semana del {inicio:%d/%m/%Y}",
        cambios_de_turno=config["dotacion"].get("cambios_de_turno"),
        cuantil=config["dotacion"]["cuantil"],
        nombre_demanda=config["demanda"]["nombre"],
        etiquetas=fechas_especiales.etiquetas_semana(pd.Timestamp(resultado["fecha"].min()), config),
    )
    print(f"   {csv}\n   {excel}")

    print("3/3 Gráficos")
    serie, _ = pronostico.preparar_serie(config)
    generar_figuras(config, serie, artefacto["backtest"], resultado)
    print("Listo.")
    return {"artefacto": artefacto, "pronostico": resultado}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce el pipeline completo.")
    parser.add_argument("--config", default="configs/demo_uci.yaml")
    parser.add_argument("--semana", default=None, help="Lunes de la semana a pronosticar (AAAA-MM-DD).")
    argumentos = parser.parse_args()
    ejecutar(argumentos.config, argumentos.semana)


if __name__ == "__main__":
    main()
