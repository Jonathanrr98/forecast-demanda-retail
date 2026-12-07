"""Salidas para el negocio: el CSV para Relevo y un Excel semanal."""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from forecast_demanda.graficos import FONDO_VACIO, NOMBRES_DIA, RAMPA_NARANJA

# Contrato del CSV que lee Relevo. Si cambia, hay que avisar a quien lo consume.
COLUMNAS_CSV = ["sucursal", "fecha", "hora", "demanda_p50", "demanda_p80", "personas_sugeridas", "metodo"]


def tabla_dotacion(pronostico: pd.DataFrame) -> pd.DataFrame:
    """Da formato al pronóstico según el contrato del CSV.

    - fecha: AAAA-MM-DD
    - hora: hora de inicio de la franja (0 a 23); la franja dura una hora.
    - demanda_p50 / demanda_p80: demanda esperada (tickets, pedidos o clientes), con un decimal.
    - personas_sugeridas: entero, calculado con el cuantil configurado.
    - metodo: método de pronóstico usado para esa sucursal.
    Solo se incluyen las horas en que el comercio atiende.
    """
    tabla = pronostico.copy()
    tabla["fecha"] = pd.to_datetime(tabla["fecha"]).dt.strftime("%Y-%m-%d")
    tabla["hora"] = tabla["hora"].astype(int)
    tabla[["demanda_p50", "demanda_p80"]] = tabla[["demanda_p50", "demanda_p80"]].round(1)
    tabla["personas_sugeridas"] = tabla["personas_sugeridas"].astype(int)
    # Si hay eventos cargados en la app, se agrega una columna al final con su nombre.
    columnas = COLUMNAS_CSV + (["evento"] if "evento" in tabla else [])
    return tabla[columnas].sort_values(["sucursal", "fecha", "hora"]).reset_index(drop=True)


def escribir_csv(pronostico: pd.DataFrame, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla_dotacion(pronostico).to_csv(ruta, index=False)
    return ruta


def resumen_por_dia(tabla: pd.DataFrame) -> pd.DataFrame:
    """Totales por sucursal y día: horas abiertas, demanda y horas-persona."""
    resumen = (
        tabla.groupby(["sucursal", "fecha"])
        .agg(
            horas_abiertas=("hora", "size"),
            abre=("hora", "min"),
            cierra=("hora", "max"),
            demanda_total_p50=("demanda_p50", "sum"),
            demanda_total_p80=("demanda_p80", "sum"),
            horas_persona=("personas_sugeridas", "sum"),
            maximo_personas=("personas_sugeridas", "max"),
        )
        .reset_index()
    )
    resumen["cierra"] = resumen["cierra"] + 1
    dias = pd.to_datetime(resumen["fecha"]).dt.day_of_week
    resumen.insert(2, "dia", [NOMBRES_DIA[d] for d in dias])
    return resumen.round(1)


def cambios_de_turno_por_defecto(tabla: pd.DataFrame) -> list[int]:
    """Un cambio de turno a mitad del horario más amplio de la semana."""
    return [int(round((tabla["hora"].min() + tabla["hora"].max() + 1) / 2))]


def dotacion_por_turno(tabla: pd.DataFrame, cambios: list[int]) -> pd.DataFrame:
    """Agrupa la dotación por hora en turnos.

    `cambios` son las horas en que empieza un turno nuevo (por ejemplo [13]
    arma un turno hasta las 13 y otro desde las 13). Cada turno lleva las
    personas de su hora más exigente, para que ninguna hora quede corta; a
    cambio, sobra gente en las horas más tranquilas del turno. Por eso se
    devuelven las horas-persona de ambos planes.
    """
    cortes = sorted(set(int(c) for c in cambios))
    tabla = tabla.assign(turno=tabla["hora"].apply(lambda h: sum(h >= c for c in cortes) + 1))
    turnos = (
        tabla.groupby(["sucursal", "fecha", "turno"])
        .agg(
            inicio=("hora", "min"),
            fin=("hora", "max"),
            horas=("hora", "size"),
            personas=("personas_sugeridas", "max"),
            personas_minimas=("personas_sugeridas", "min"),
            horas_persona_por_hora=("personas_sugeridas", "sum"),
        )
        .reset_index()
    )
    turnos["fin"] = turnos["fin"] + 1
    turnos["horas_persona_turno"] = turnos["personas"] * turnos["horas"]
    dias = pd.to_datetime(turnos["fecha"]).dt.day_of_week
    turnos.insert(2, "dia", [NOMBRES_DIA[d] for d in dias])
    turnos["horario"] = [f"{i:02d}:00 a {f:02d}:00" for i, f in zip(turnos["inicio"], turnos["fin"])]
    return turnos


# Estilo del Excel imprimible: la misma rampa naranja que la app.
RAMPA_EXCEL = [c.lstrip("#").upper() for c in RAMPA_NARANJA]
GRIS_CERRADO = FONDO_VACIO.lstrip("#").upper()
NOMBRES_PLAN = {0.5: "plan ajustado", 0.8: "plan con margen", 0.9: "plan prudente"}


def _relleno_carga(personas: float, maximo: float) -> tuple[PatternFill, Font]:
    """Color de fondo según la carga (más oscuro = más personas) y letra legible encima."""
    nivel = 0 if maximo <= 0 else min(len(RAMPA_EXCEL) - 1, round(personas / maximo * (len(RAMPA_EXCEL) - 1)))
    color = RAMPA_EXCEL[nivel]
    letra = Font(bold=True, size=13, color="FFFFFF" if nivel >= 4 else "1F1F1F")
    return PatternFill("solid", start_color=color, end_color=color), letra


def _preparar_impresion(hoja, horizontal: bool, filas_titulo: str | None = None) -> None:
    hoja.page_setup.orientation = "landscape" if horizontal else "portrait"
    hoja.page_setup.paperSize = hoja.PAPERSIZE_A4
    hoja.page_setup.fitToWidth = 1
    hoja.page_setup.fitToHeight = 0
    hoja.sheet_properties.pageSetUpPr.fitToPage = True
    hoja.print_options.horizontalCentered = True
    hoja.page_margins.left = hoja.page_margins.right = 0.4
    if filas_titulo:
        hoja.print_title_rows = filas_titulo


def _encabezado(hoja, fila: int, textos: list[str]) -> None:
    borde = Border(bottom=Side(style="medium", color="7F7F7F"))
    for columna, texto in enumerate(textos, start=1):
        celda = hoja.cell(row=fila, column=columna, value=texto)
        celda.font = Font(bold=True)
        celda.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        celda.border = borde


def _hoja_semana(libro, tabla: pd.DataFrame, titulo: str, subtitulo: str, etiquetas: dict, notas: list[str]) -> None:
    """Grilla día × hora con las personas de cada franja, para pegar en la cartelera."""
    hoja = libro.create_sheet("Semana", 0)
    hoja["A1"] = titulo
    hoja["A1"].font = Font(bold=True, size=16)
    hoja["A2"] = subtitulo
    hoja["A2"].font = Font(italic=True, color="595959")
    horas = list(range(int(tabla["hora"].min()), int(tabla["hora"].max()) + 1))
    maximo = float(tabla["personas_sugeridas"].max())
    fila = 4
    fino = Side(style="thin", color="BFBFBF")
    for sucursal, del_local in tabla.groupby("sucursal"):
        if tabla["sucursal"].nunique() > 1:
            hoja.cell(row=fila, column=1, value=f"Sucursal: {sucursal}").font = Font(bold=True, size=13)
            fila += 1
        _encabezado(hoja, fila, ["Día"] + [f"{h} h" for h in horas])
        fila += 1
        lunes = pd.Timestamp(del_local["fecha"].min())
        lunes -= pd.Timedelta(days=lunes.day_of_week)
        por_hora = del_local.assign(fecha=pd.to_datetime(del_local["fecha"])).set_index(["fecha", "hora"])
        for k in range(7):
            dia = lunes + pd.Timedelta(days=k)
            marcas = " ".join(dict.fromkeys(m.split(" ")[0] for m in etiquetas.get(dia, [])))
            celda = hoja.cell(row=fila, column=1, value=f"{NOMBRES_DIA[dia.day_of_week]} {dia:%d/%m} {marcas}".strip())
            celda.font = Font(bold=True)
            for j, hora in enumerate(horas, start=2):
                celda = hoja.cell(row=fila, column=j)
                celda.alignment = Alignment(horizontal="center", vertical="center")
                celda.border = Border(left=fino, right=fino, top=fino, bottom=fino)
                if (dia, hora) in por_hora.index:
                    fila_plan = por_hora.loc[(dia, hora)]
                    personas = int(fila_plan["personas_sugeridas"])
                    evento = str(fila_plan.get("evento", "") or "")
                    celda.value = f"{personas} {evento.split(' ')[0]}".strip() if evento else personas
                    celda.fill, celda.font = _relleno_carga(personas, maximo)
                else:
                    celda.fill = PatternFill("solid", start_color=GRIS_CERRADO, end_color=GRIS_CERRADO)
            hoja.row_dimensions[fila].height = 26
            fila += 1
        fila += 1
    hoja.cell(row=fila, column=1, value="Cada celda es una hora: más oscura = más personas. Gris: cerrado.").font = Font(
        italic=True, color="595959"
    )
    for nota in notas:
        fila += 1
        hoja.cell(row=fila, column=1, value=nota)
    hoja.column_dimensions["A"].width = 20
    for j in range(2, len(horas) + 2):
        hoja.column_dimensions[hoja.cell(row=1, column=j).column_letter].width = 7
    _preparar_impresion(hoja, horizontal=True)


def _hoja_dia(libro, nombre_hoja: str, del_dia: pd.DataFrame, titulo: str, maximo: float, nombre_demanda: str) -> None:
    """Una hoja por día, en vertical: la franja, lo esperado y las personas, con color por carga."""
    hoja = libro.create_sheet(nombre_hoja[:31])
    hoja["A1"] = titulo
    hoja["A1"].font = Font(bold=True, size=16)
    hoja["A2"] = f"Personas por hora. Total del día: {int(del_dia['personas_sugeridas'].sum())} horas de trabajo."
    hoja["A2"].font = Font(italic=True, color="595959")
    columnas = ["Franja", f"{nombre_demanda.capitalize()} esperados", "Con margen", "Personas"]
    con_evento = "evento" in del_dia and del_dia["evento"].astype(bool).any()
    if con_evento:
        columnas.append("Evento")
    _encabezado(hoja, 4, columnas)
    fino = Side(style="thin", color="BFBFBF")
    for i, (_, fila_plan) in enumerate(del_dia.sort_values("hora").iterrows(), start=5):
        hora = int(fila_plan["hora"])
        valores = [f"{hora:02d}:00 a {hora + 1:02d}:00", round(float(fila_plan["demanda_p50"])),
                   round(float(fila_plan["demanda_p80"])), int(fila_plan["personas_sugeridas"])]
        if con_evento:
            valores.append(fila_plan.get("evento", ""))
        for j, valor in enumerate(valores, start=1):
            celda = hoja.cell(row=i, column=j, value=valor)
            celda.border = Border(left=fino, right=fino, top=fino, bottom=fino)
            celda.alignment = Alignment(horizontal="left" if j in (1, 5) else "center", vertical="center")
        hoja.cell(row=i, column=4).fill, hoja.cell(row=i, column=4).font = _relleno_carga(
            int(fila_plan["personas_sugeridas"]), maximo
        )
        hoja.row_dimensions[i].height = 24
    for letra, ancho in zip("ABCDE", (18, 16, 13, 11, 32)):
        hoja.column_dimensions[letra].width = ancho
    _preparar_impresion(hoja, horizontal=False, filas_titulo="4:4")


def escribir_excel(
    pronostico: pd.DataFrame,
    ruta: str | Path,
    titulo: str = "",
    cambios_de_turno: list[int] | None = None,
    cuantil: float = 0.8,
    nombre_demanda: str = "clientes",
    etiquetas: dict | None = None,
    notas: list[str] | None = None,
) -> Path:
    """Excel semanal listo para imprimir y pegar en la cartelera.

    Hojas: "Semana" (grilla día × hora coloreada según la carga), "Resumen",
    "Turnos" (si se indican cambios de turno) y una hoja por día con el detalle
    por hora. Todas se imprimen en A4, ajustadas al ancho de la página.
    `etiquetas` ({fecha: ["🎉 Feriado", ...]}) y `notas` (frases) son opcionales.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla = tabla_dotacion(pronostico)
    etiquetas = {pd.Timestamp(k): v for k, v in (etiquetas or {}).items()}
    titulo = titulo or "Dotación sugerida para la semana"
    subtitulo = f"Personas calculadas con el {NOMBRES_PLAN.get(cuantil, f'P{round(cuantil * 100)}')}. Una franja = una hora."
    maximo = float(tabla["personas_sugeridas"].max())

    libro = Workbook()
    libro.remove(libro.active)
    _hoja_semana(libro, tabla, titulo, subtitulo, etiquetas, notas or [])

    resumen = resumen_por_dia(tabla).rename(columns={
        "sucursal": "Sucursal", "fecha": "Fecha", "dia": "Día", "horas_abiertas": "Horas abierto", "abre": "Abre",
        "cierra": "Cierra", "demanda_total_p50": f"{nombre_demanda.capitalize()} esperados",
        "demanda_total_p80": "Con margen", "horas_persona": "Horas de trabajo", "maximo_personas": "Máximo de personas",
    })
    hojas_tablas = {"Resumen": resumen}
    if cambios_de_turno:
        turnos = dotacion_por_turno(tabla, cambios_de_turno)
        hojas_tablas["Turnos"] = turnos[["sucursal", "fecha", "dia", "turno", "horario", "personas", "horas_persona_turno"]].rename(
            columns={"sucursal": "Sucursal", "fecha": "Fecha", "dia": "Día", "turno": "Turno", "horario": "Horario",
                     "personas": "Personas", "horas_persona_turno": "Horas de trabajo"}
        )
    for nombre, datos_hoja in hojas_tablas.items():
        hoja = libro.create_sheet(nombre)
        hoja["A1"] = "Turnos: cada uno con las personas de su hora más exigente." if nombre == "Turnos" else titulo
        hoja["A1"].font = Font(bold=True, size=14)
        _encabezado(hoja, 3, list(datos_hoja.columns))
        for i, fila_datos in enumerate(datos_hoja.itertuples(index=False), start=4):
            for j, valor in enumerate(fila_datos, start=1):
                hoja.cell(row=i, column=j, value=valor.item() if hasattr(valor, "item") else valor)
        for j, columna in enumerate(datos_hoja.columns, start=1):
            ancho = max([len(str(columna))] + [len(str(v)) for v in datos_hoja.iloc[:, j - 1]])
            hoja.column_dimensions[hoja.cell(row=3, column=j).column_letter].width = min(max(ancho + 2, 9), 30)
        _preparar_impresion(hoja, horizontal=True, filas_titulo="3:3")

    for (sucursal, fecha), del_dia in tabla.groupby(["sucursal", "fecha"]):
        fecha_ts = pd.Timestamp(fecha)
        nombre = f"{NOMBRES_DIA[fecha_ts.day_of_week][:3]} {fecha_ts:%d-%m}"
        if tabla["sucursal"].nunique() > 1:
            nombre = f"{sucursal[:18]} {nombre}"
        marcas = ", ".join(etiquetas.get(fecha_ts, []))
        titulo_dia = f"{NOMBRES_DIA[fecha_ts.day_of_week]} {fecha_ts:%d/%m/%Y}" + (f" · {marcas}" if marcas else "")
        if tabla["sucursal"].nunique() > 1:
            titulo_dia = f"{sucursal} · {titulo_dia}"
        _hoja_dia(libro, nombre, del_dia, titulo_dia, maximo, nombre_demanda)
    libro.save(ruta)
    return ruta
