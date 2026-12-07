"""Genera los datos de las demos de la app, ya agregados por hora.

La app web no descarga ni procesa los archivos originales (el Excel de UCI
pesa 45 MB y tarda un minuto en leerse): usa estas versiones agregadas.

    python scripts/preparar_demos.py
"""

from pathlib import Path

from forecast_demanda import datos
from forecast_demanda.adaptadores import cargar_transacciones
from forecast_demanda.config import cargar_config

RAIZ = Path(__file__).resolve().parent.parent
DEMOS = ["demo_uci", "panaderia_edimburgo"]


def main() -> None:
    carpeta = RAIZ / "datos_demo"
    carpeta.mkdir(exist_ok=True)
    for nombre in DEMOS:
        config = cargar_config(RAIZ / "configs" / f"{nombre}.yaml")
        agregado = datos.agregar_por_hora(cargar_transacciones(config))
        ruta = carpeta / f"{nombre}_por_hora.csv"
        agregado.to_csv(ruta, index=False)
        print(f"{ruta.name}: {len(agregado):,} horas con ventas")


if __name__ == "__main__":
    main()
