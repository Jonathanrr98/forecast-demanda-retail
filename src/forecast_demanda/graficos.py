"""Gráficos del proyecto, con un estilo común.

Colores: un azul para el pronóstico y escala secuencial de azules para el mapa
de calor; tinta oscura para la demanda real; naranja solo para la dotación.
Nunca dos escalas en un mismo eje: si hay dos medidas, van en paneles separados.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: los gráficos se guardan en archivo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from forecast_demanda.calendario import DIAS

TINTA = "#191919"
TINTA_SECUNDARIA = "#666666"
GRILLA = "#e7e7e7"
EJE = "#c2c2c2"
FONDO_VACIO = "#f3f3f3"
AZUL = "#257de0"
AZUL_CLARO = "#b6d5f8"
NARANJA = "#f47230"
RAMPA_NARANJA = ["#fde4d6", "#fbc4a5", "#f89a6c", "#f47230", "#d45512", "#a43f0b"]
RAMPA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

NOMBRES_DIA = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


def aplicar_estilo() -> None:
    """Estilo sobrio: grilla tenue, sin bordes de más, tipografía del sistema."""
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 11,
            "axes.edgecolor": EJE,
            "axes.labelcolor": TINTA_SECUNDARIA,
            "axes.titlecolor": TINTA,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRILLA,
            "grid.linewidth": 0.8,
            "xtick.color": TINTA_SECUNDARIA,
            "ytick.color": TINTA_SECUNDARIA,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
        }
    )


def _subtitulo(ax, texto: str) -> None:
    ax.text(0, 1.02, texto, transform=ax.transAxes, color=TINTA_SECUNDARIA, fontsize=10.5, va="bottom")


def _guardar(fig, ruta: str | Path | None) -> None:
    if ruta:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta)


MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def _fechas_en_espanol(ax, fechas: pd.DatetimeIndex) -> None:
    """Marcas trimestrales en el eje x con el mes abreviado en español."""
    inicio = fechas.min().to_period("Q").start_time
    marcas = pd.date_range(inicio, fechas.max(), freq="QS")
    marcas = marcas[marcas >= fechas.min()]
    ax.set_xticks(marcas, [f"{MESES[m.month - 1]} {m.year}" for m in marcas])


def tabla_mapa_calor(serie: pd.DataFrame, variable: str = "tickets") -> pd.DataFrame:
    """Demanda promedio por día de la semana (filas) y hora (columnas), solo horas abiertas."""
    abiertas = serie[serie["abierto"]]
    tabla = abiertas.pivot_table(index="dia_semana", columns="hora", values=variable, aggfunc="mean")
    return tabla.reindex(range(7))


def mapa_calor(serie: pd.DataFrame, variable: str = "tickets", titulo: str = "", ruta=None, nombre: str = "pedidos"):
    """Mapa de calor día de la semana × hora con la demanda promedio."""
    aplicar_estilo()
    tabla = tabla_mapa_calor(serie, variable)
    horas = list(tabla.columns)
    valores = tabla.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
    mapa = LinearSegmentedColormap.from_list("azules", RAMPA_AZUL)
    mapa.set_bad(FONDO_VACIO)
    imagen = ax.imshow(np.ma.masked_invalid(valores), cmap=mapa, aspect="auto", vmin=0)

    maximo = np.nanmax(valores)
    for fila in range(valores.shape[0]):
        for col in range(valores.shape[1]):
            valor = valores[fila, col]
            if np.isnan(valor):
                continue
            color = "white" if valor > 0.45 * maximo else TINTA
            ax.text(col, fila, f"{valor:.1f}", ha="center", va="center", fontsize=9, color=color)

    ax.set_xticks(range(len(horas)), [f"{h}" for h in horas])
    ax.set_yticks(range(7), NOMBRES_DIA)
    ax.tick_params(length=0)
    ax.set_xlabel("Hora de inicio de la franja")
    ax.set_title(titulo or f"¿Cuándo llegan los {nombre}?", pad=28)
    _subtitulo(ax, f"{nombre.capitalize()} promedio por hora · las celdas grises son horas sin atención")
    barra = fig.colorbar(imagen, ax=ax, fraction=0.025, pad=0.02)
    barra.outline.set_visible(False)
    barra.ax.tick_params(color=EJE, labelcolor=TINTA_SECUNDARIA)
    barra.set_label(f"{nombre.capitalize()} por hora", color=TINTA_SECUNDARIA)
    _guardar(fig, ruta)
    return fig


def demanda_semanal(serie: pd.DataFrame, variable: str = "tickets", ruta=None, nombre: str = "pedidos"):
    """Demanda total por semana: muestra la estacionalidad anual."""
    aplicar_estilo()
    semanal = (
        serie.set_index("fecha_hora")[variable].resample("W-MON", label="left", closed="left").sum()
    )
    # La última semana puede estar incompleta (los datos se cortan a mitad de
    # semana): mostrarla parecería una caída de demanda que no ocurrió.
    if serie["fecha_hora"].max().normalize() < semanal.index[-1] + pd.Timedelta(days=6):
        semanal = semanal.iloc[:-1]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(semanal.index, semanal.values, color=AZUL, linewidth=2)
    ax.set_ylim(bottom=0)
    _fechas_en_espanol(ax, semanal.index)
    ax.set_ylabel(f"{nombre.capitalize()} por semana")
    ax.set_title("Demanda semanal", pad=28)
    _subtitulo(ax, "Las caídas a fin de año son el cierre por Navidad; los picos, la temporada previa")
    _guardar(fig, ruta)
    return fig


def real_vs_pronostico(semana: pd.DataFrame, titulo: str = "", ruta=None, nombre: str = "pedidos"):
    """Demanda real y pronóstico de una semana, con la banda P50–P80.

    `semana` tiene una fila por hora abierta, con las columnas fecha_hora,
    real, p50 y p80. Las horas cerradas no se dibujan: el eje x recorre solo
    las horas de atención, día tras día, para no gastar espacio en noches.
    """
    aplicar_estilo()
    semana = semana.dropna(subset=["p50"]).sort_values("fecha_hora").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    dia = semana["fecha_hora"].dt.normalize()

    # Cada día se dibuja por separado, para que las líneas no unan el cierre
    # de un día con la apertura del siguiente.
    for i, (_, horas) in enumerate(semana.groupby(dia)):
        x = horas.index
        primero = i == 0
        ax.fill_between(x, horas["p50"], horas["p80"], color=AZUL_CLARO, linewidth=0,
                        label="Rango con margen" if primero else None)
        ax.plot(x, horas["p50"], color=AZUL, linewidth=2, label="Pronóstico más probable" if primero else None)
        ax.plot(x, horas["real"], color=TINTA, linewidth=1.6, marker="o", markersize=3.5,
                label="Demanda real" if primero else None)
        if not primero:
            ax.axvline(x.min() - 0.5, color=EJE, linewidth=1, zorder=0)

    centros = semana.groupby(dia).apply(lambda g: g.index.to_numpy().mean(), include_groups=False)
    ax.set_xticks(centros.to_numpy(), [f"{NOMBRES_DIA[d.day_of_week]} {d.day}" for d in centros.index])
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.8, len(semana) - 0.2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"{nombre.capitalize()} por hora")
    ax.set_title(titulo or "Demanda real frente al pronóstico", pad=28)
    _subtitulo(ax, "Pronóstico hecho el domingo anterior, para toda la semana hora por hora")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.08))
    _guardar(fig, ruta)
    return fig


def dotacion_dia(
    dia: pd.DataFrame, titulo: str = "", ruta=None, nombre: str = "pedidos", cuantil: str = "el plan con margen"
):
    """Pronóstico por hora y personas sugeridas para un día, en dos paneles.

    `dia` tiene las columnas hora, demanda_p50, demanda_p80 y personas_sugeridas.
    """
    aplicar_estilo()
    fig, (arriba, abajo) = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.35}
    )
    horas = dia["hora"].to_numpy()
    ancho = 0.38
    arriba.bar(horas - ancho / 2 - 0.01, dia["demanda_p50"], width=ancho, color=AZUL, label="Más probable")
    arriba.bar(horas + ancho / 2 + 0.01, dia["demanda_p80"], width=ancho, color=AZUL_CLARO, label="Con margen")
    arriba.set_ylabel(f"{nombre.capitalize()} por hora")
    arriba.set_title(titulo or "De la demanda a las personas", pad=28)
    _subtitulo(arriba, f"Arriba: {nombre} esperados. Abajo: personas sugeridas, según {cuantil}")
    arriba.legend(loc="upper right", ncol=2)
    arriba.grid(axis="x", visible=False)
    arriba.tick_params(axis="x", length=0)

    barras = abajo.bar(horas, dia["personas_sugeridas"], width=0.6, color=NARANJA)
    abajo.bar_label(barras, padding=2, color=TINTA, fontsize=10)
    abajo.set_ylabel("Personas")
    abajo.set_ylim(0, dia["personas_sugeridas"].max() + 1.2)
    abajo.yaxis.get_major_locator().set_params(integer=True)
    abajo.grid(axis="x", visible=False)
    abajo.set_xticks(horas, [f"{h}–{h + 1}" for h in horas])
    abajo.tick_params(axis="x", length=0, labelsize=9.5)
    abajo.set_xlabel("Franja horaria")
    _guardar(fig, ruta)
    return fig


def mapa_personas(plan: pd.DataFrame, titulo: str = "", ruta=None):
    """Grilla día × hora de la semana planificada con las personas sugeridas en cada celda.

    `plan` tiene fecha, hora y personas_sugeridas (solo horas abiertas). Se lee
    como una grilla de turnos: cuanto más oscura la celda, más personas.
    """
    aplicar_estilo()
    plan = plan.assign(fecha=pd.to_datetime(plan["fecha"]))
    inicio = plan["fecha"].min() - pd.Timedelta(days=plan["fecha"].min().day_of_week)
    dias = pd.date_range(inicio, periods=7, freq="D")
    horas = list(range(int(plan["hora"].min()), int(plan["hora"].max()) + 1))
    tabla = plan.pivot_table(index="fecha", columns="hora", values="personas_sugeridas", aggfunc="max")
    tabla = tabla.reindex(index=dias, columns=horas)
    valores = tabla.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
    maximo = max(np.nanmax(valores), 1)
    mapa = LinearSegmentedColormap.from_list("naranjas", RAMPA_NARANJA)
    mapa.set_bad(FONDO_VACIO)
    ax.imshow(np.ma.masked_invalid(valores), cmap=mapa, aspect="auto", vmin=0, vmax=maximo)
    for fila in range(valores.shape[0]):
        for col in range(valores.shape[1]):
            valor = valores[fila, col]
            if np.isnan(valor):
                continue
            color = "white" if valor > 0.55 * maximo else TINTA
            ax.text(col, fila, f"{valor:.0f}", ha="center", va="center", fontsize=11, color=color, weight="bold")
    # Líneas blancas finas entre celdas, como una grilla de turnos.
    ax.set_xticks(np.arange(-0.5, len(horas)), minor=True)
    ax.set_yticks(np.arange(-0.5, 7), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(len(horas)), [f"{h}" for h in horas])
    ax.set_yticks(range(7), [f"{NOMBRES_DIA[d.day_of_week]} {d:%d/%m}" for d in dias])
    ax.tick_params(length=0)
    ax.set_xlabel("Hora de inicio de la franja")
    ax.set_title(titulo or "Personas sugeridas por hora", pad=28)
    _subtitulo(ax, "Cada celda es una hora: cuanto más oscura, más personas · gris: cerrado")
    _guardar(fig, ruta)
    return fig
