"""App web para probar el pronóstico de demanda y la dotación sugerida.

    streamlit run app.py

Permite usar las dos demos o subir las ventas de un comercio (CSV o Excel,
una fila por venta o totales por hora), revisar cómo se leyeron, ajustar los
parámetros de dotación y descargar el CSV y el Excel resultantes.

Los archivos subidos se procesan en memoria y las cachés que los contienen
vencen a la hora (TTL), para no retener datos de nadie más de lo necesario.
"""

import io
import re
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from forecast_demanda import datos, dotacion, evaluacion, graficos, pronostico, reportes
from forecast_demanda.adaptadores import csv_generico
from forecast_demanda.config import config_desde_dict
from forecast_demanda.esquema import validar_transacciones

RAIZ = Path(__file__).resolve().parent
DEMOS = {
    "Demo: tienda online (Reino Unido)": "demo_uci",
    "Demo: panadería (Edimburgo)": "panaderia_edimburgo",
}
OPCION_CSV = "Subir mis ventas (CSV o Excel)"
POR_VENTA = "Una fila por venta o por ticket"
POR_HORA = "Totales por hora"
CADA_FILA = "(cada fila es una venta)"
TTL = 3600  # segundos que se guardan en memoria los datos subidos
NINGUNA = "(ninguna)"

st.set_page_config(page_title="Pronóstico de demanda y dotación", page_icon="📊", layout="wide")


# --- Carga de datos (con caché) ----------------------------------------------


@st.cache_data(show_spinner=False)
def leer_config_demo(nombre: str) -> dict:
    with open(RAIZ / "configs" / f"{nombre}.yaml", encoding="utf-8") as archivo:
        return yaml.safe_load(archivo)


@st.cache_data(show_spinner=False)
def agregado_demo(nombre: str) -> pd.DataFrame:
    agregado = pd.read_csv(RAIZ / "datos_demo" / f"{nombre}_por_hora.csv", parse_dates=["fecha_hora"])
    agregado["sucursal"] = agregado["sucursal"].astype(str)
    return agregado


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=10)
def leer_archivo(contenido: bytes, nombre: str) -> pd.DataFrame:
    if nombre.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(contenido), sheet_name=0)
    # sep=None detecta el separador (coma, punto y coma, tabulación). Muchas
    # cajas exportan en Latin-1 en lugar de UTF-8.
    try:
        return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding="latin-1")


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=10)
def agregado_desde_archivo(
    contenido: bytes, nombre: str, tipo: str, columnas: dict, formato_fecha: str | None
) -> tuple[pd.DataFrame, dict]:
    """Devuelve la demanda por hora y un informe de cuántas filas se descartaron."""
    crudo = leer_archivo(contenido, nombre)
    informe = {}
    if tipo == POR_HORA:
        agregado = csv_generico.totales_por_hora(crudo, columnas, formato_fecha or None, informe)
    else:
        convertidas = csv_generico.convertir(crudo, columnas, formato_fecha or None, informe)
        agregado = datos.agregar_por_hora(validar_transacciones(convertidas))
    if agregado.empty:
        raise ValueError("No quedó ninguna fila válida. Revisa las columnas elegidas y el formato de fecha.")
    return agregado, informe


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=10)
def armar_serie(agregado: pd.DataFrame, config_calendario: dict):
    return datos.construir_serie(agregado, config_calendario)


@st.cache_resource(show_spinner=False, ttl=TTL, max_entries=10)
def entrenar(_serie: pd.DataFrame, _horarios: dict, clave: str, config_texto: str) -> dict:
    """Backtesting y entrenamiento. `clave` y `config_texto` identifican la caché."""
    config = config_desde_dict(yaml.safe_load(config_texto), RAIZ)
    return pronostico.entrenar_serie(_serie, _horarios, config)


PISTAS = {
    "fecha_hora": ["fecha y hora", "día y hora", "dia y hora", "fecha_hora", "fechahora", "datetime", "timestamp"],
    "fecha": ["fecha", "date", "dia", "día"],
    "hora": ["hora", "time"],
    "ticket_id": ["ticket", "factura", "invoice", "pedido", "boleta", "comprobante", "transac", "orden"],
    "cantidad": ["cliente", "cantidad", "tickets", "ventas", "total", "count"],
    "sucursal": ["sucursal", "local", "tienda", "store", "branch", "punto de venta"],
}


def adivinar(columnas: list[str], dato: str, excluir: tuple = ()) -> str | None:
    """La primera columna cuyo nombre contiene alguna pista del dato."""
    for pista in PISTAS[dato]:
        for columna in columnas:
            if pista in columna.lower() and columna not in excluir:
                return columna
    return None


def indice(opciones: list, valor, defecto: int = 0) -> int:
    return opciones.index(valor) if valor in opciones else defecto


def tabla_horario(horario: dict) -> pd.DataFrame:
    """Horario por día, legible: 08:00 a 18:00, o Cerrado."""
    filas = []
    for dia in range(7):
        horas = horario.get(dia, [])
        filas.append({
            "Día": graficos.NOMBRES_DIA[dia],
            "Horario": f"{min(horas):02d}:00 a {max(horas) + 1:02d}:00" if horas else "Cerrado",
        })
    return pd.DataFrame(filas)


def excel_en_memoria(resultado: pd.DataFrame, titulo: str, cambios: list[int], cuantil: float) -> bytes:
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = reportes.escribir_excel(
            resultado, Path(carpeta) / "dotacion.xlsx", titulo=titulo, cambios_de_turno=cambios, cuantil=cuantil
        )
        return ruta.read_bytes()


def leer_cambios_de_turno(texto: str) -> list[int]:
    """'13' o '12, 16' -> [13] o [12, 16]. Ignora lo que no sea una hora válida."""
    horas = [int(x) for x in re.findall(r"\d+", texto)]
    return sorted({h for h in horas if 0 < h < 24})


def configuracion_para_descargar(cambios: list[int]) -> str:
    """YAML para correr lo mismo con la línea de comandos, por ejemplo cada semana."""
    dotacion_yaml = {**config_dotacion, "cuantil": float(cuantil), "cambios_de_turno": cambios}
    if fuente in DEMOS:
        propia = leer_config_demo(DEMOS[fuente])
        propia = {**propia, "dotacion": dotacion_yaml}
        propia.setdefault("modelo", {})["semanas_prueba"] = semanas_prueba
    else:
        columnas_yaml = dict(columnas)
        propia = {
            "nombre": "Mi comercio",
            "fuente": {
                "adaptador": "csv_generico",
                "tipo": "totales_por_hora" if tipo == POR_HORA else "por_venta",
                "ruta": f"data/raw/{archivo.name}",
                "separador": "auto",
                "columnas": columnas_yaml,
            },
            "calendario": {k: config_base["calendario"][k] for k in ("pais_feriados", "cierra_en_feriados")},
            "demanda": {"nombre": nombre_demanda},
            "modelo": {"semanas_prueba": semanas_prueba},
            "dotacion": dotacion_yaml,
            "salidas": {"carpeta_salidas": "outputs/mi_comercio", "carpeta_figuras": "reports/figures/mi_comercio"},
        }
        if formato_fecha:
            propia["fuente"]["formato_fecha"] = formato_fecha
    encabezado = (
        "# Configuración generada con la app web. Para usarla con la línea de comandos:\n"
        f"#   1. Copia tu archivo de ventas a {propia['fuente'].get('ruta', 'la ruta indicada abajo')}\n"
        "#   2. Guarda este archivo en configs/mi_comercio.yaml\n"
        "#   3. python -m forecast_demanda.pipeline --config configs/mi_comercio.yaml\n"
        "# Cada semana, con el archivo actualizado, el paso 3 genera el CSV y el Excel nuevos.\n\n"
    )
    return encabezado + yaml.safe_dump(propia, allow_unicode=True, sort_keys=False)


# --- Barra lateral -------------------------------------------------------------

st.sidebar.title("Configuración")
fuente = st.sidebar.radio("Datos", list(DEMOS) + [OPCION_CSV])

if fuente in DEMOS:
    nombre_demo = DEMOS[fuente]
    config_base = leer_config_demo(nombre_demo)
    config_base.pop("fuente", None)
    config_base.pop("salidas", None)
    agregado = agregado_demo(nombre_demo)
    clave_datos = nombre_demo
else:
    config_base = {"demanda": {"nombre": "clientes"}, "calendario": {}}
    archivo = st.sidebar.file_uploader("Archivo de ventas", type=["csv", "xlsx"])
    st.sidebar.caption(
        "🔒 Tu archivo se procesa en la memoria del servidor solo para calcular el pronóstico: "
        "no se guarda en disco ni se comparte, y se descarta como máximo a la hora. "
        "Si prefieres que no salga de tu computadora, puedes [correr la herramienta localmente]"
        "(https://github.com/Jonathanrr98/forecast-demanda-retail#cómo-reproducirlo)."
    )
    informe = {}
    if archivo is None:
        agregado = None
    else:
        contenido = archivo.getvalue()
        try:
            columnas_archivo = [str(c) for c in leer_archivo(contenido, archivo.name).columns]
        except Exception as error:  # el mensaje se muestra a quien subió el archivo
            st.sidebar.error(f"No se pudo abrir el archivo: {error}")
            st.stop()
        tipo = st.sidebar.radio(
            "¿Qué trae cada fila?", [POR_VENTA, POR_HORA],
            help="Una fila por venta: la exportación habitual de la caja. "
            "Totales por hora: un archivo que ya dice cuántos clientes o tickets hubo en cada hora.",
        )
        st.sidebar.markdown("**¿Qué columna es cada dato?**")
        st.sidebar.caption("Se eligieron según los nombres de las columnas: revisa que estén bien.")
        # Primero se buscan columnas que traen fecha y hora juntas; si no, separadas.
        col_fecha_hora = adivinar(columnas_archivo, "fecha_hora")
        col_hora = adivinar(columnas_archivo, "hora", excluir=(col_fecha_hora,))
        col_fecha = adivinar(columnas_archivo, "fecha", excluir=(col_hora,))
        dos_columnas = col_fecha_hora is None and col_hora is not None and col_fecha is not None
        separadas = st.sidebar.radio(
            "Fecha y hora", ["En una sola columna", "En dos columnas"], index=int(dos_columnas), horizontal=True
        ) == "En dos columnas"
        columnas = {}
        if separadas:
            columnas["fecha"] = st.sidebar.selectbox("Columna de fecha", columnas_archivo, index=indice(columnas_archivo, col_fecha))
            columnas["hora"] = st.sidebar.selectbox(
                "Columna de hora", columnas_archivo, index=indice(columnas_archivo, col_hora, min(1, len(columnas_archivo) - 1))
            )
        else:
            columnas["fecha_hora"] = st.sidebar.selectbox(
                "Columna de fecha y hora", columnas_archivo,
                index=indice(columnas_archivo, col_fecha_hora or col_fecha or col_hora),
            )
        usadas = tuple(columnas.values())
        if tipo == POR_HORA:
            columnas["cantidad"] = st.sidebar.selectbox(
                "Columna con la cantidad de la hora", columnas_archivo,
                index=indice(columnas_archivo, adivinar(columnas_archivo, "cantidad", usadas), len(columnas_archivo) - 1),
                help="Clientes, tickets o ventas de esa hora.",
            )
        else:
            opciones_ticket = [CADA_FILA] + columnas_archivo
            ticket = st.sidebar.selectbox(
                "Columna de número de ticket", opciones_ticket,
                index=indice(opciones_ticket, adivinar(columnas_archivo, "ticket_id", usadas)),
                help="Si una venta ocupa varias filas (una por producto), elige la columna del ticket para "
                "contarla una sola vez. Si cada fila ya es una venta, deja la primera opción.",
            )
            if ticket != CADA_FILA:
                columnas["ticket_id"] = ticket
        opciones_sucursal = [NINGUNA] + columnas_archivo
        sucursal = st.sidebar.selectbox(
            "Columna de sucursal (opcional)", opciones_sucursal,
            index=indice(opciones_sucursal, adivinar(columnas_archivo, "sucursal", tuple(columnas.values()))),
        )
        if sucursal != NINGUNA:
            columnas["sucursal"] = sucursal
        formato_fecha = st.sidebar.text_input(
            "Formato de fecha (opcional)", placeholder="%d/%m/%Y %H:%M",
            help="Déjalo vacío para detectarlo solo (día antes que mes). "
            "Usa %d día, %m mes, %Y año, %H hora, %M minutos.",
        )
        try:
            agregado, informe = agregado_desde_archivo(contenido, archivo.name, tipo, columnas, formato_fecha)
        except Exception as error:  # el mensaje se muestra a quien subió el archivo
            st.sidebar.error(f"No se pudo leer el archivo: {error}")
            agregado = None
        clave_datos = f"archivo-{hash(contenido)}-{tipo}-{columnas}-{formato_fecha}"

    with st.sidebar.expander("Calendario", expanded=True):
        config_base["calendario"]["pais_feriados"] = st.text_input("País para feriados (código ISO)", value="UY")
        config_base["calendario"]["cierra_en_feriados"] = st.checkbox("El comercio cierra en feriados", value=True)

with st.sidebar.expander("Dotación", expanded=True):
    actual = {**config_desde_dict({}, RAIZ)["dotacion"], **config_base.get("dotacion", {})}
    metodo = st.radio(
        "Método",
        ["capacidad", "erlang_c"],
        index=0 if actual["metodo"] == "capacidad" else 1,
        format_func=lambda m: "Capacidad por persona" if m == "capacidad" else "Erlang C (con espera)",
        help="Capacidad: personas = demanda / clientes por persona. "
        "Erlang C: agrega margen para que los clientes no esperen de más.",
    )
    cuantil = st.radio("Planificar con", [0.5, 0.8], index=1, horizontal=True,
                       format_func=lambda q: f"P{round(q * 100)}",
                       help="P50: demanda más probable. P80: demanda con margen (alcanza 8 de cada 10 horas).")
    minimo = st.number_input("Dotación mínima por franja", 0, 20, int(actual["dotacion_minima"]))
    if metodo == "capacidad":
        capacidad = st.number_input("Clientes que atiende una persona por hora", 1, 200, int(actual["clientes_por_persona_hora"]))
        minutos, nivel, espera = actual["minutos_atencion"], actual["nivel_servicio"], actual["espera_objetivo_min"]
    else:
        capacidad = actual["clientes_por_persona_hora"]
        minutos = st.number_input("Minutos de atención por cliente", 0.5, 60.0, float(actual["minutos_atencion"]), step=0.5)
        nivel = st.slider("Clientes que esperan menos que el objetivo", 0.5, 0.99, float(actual["nivel_servicio"]), 0.01, format="%.2f")
        espera = st.number_input("Espera objetivo (minutos)", 0.5, 30.0, float(actual["espera_objetivo_min"]), step=0.5)
    costo_hora = st.number_input(
        "Costo de una hora de trabajo (opcional)", 0.0, 1_000_000.0, 0.0, step=10.0,
        help="En tu moneda. Si lo indicas, se estima cuánto cuesta cada plan de dotación.",
    )

config_dotacion = {
    "metodo": metodo,
    "cuantil": cuantil,
    "dotacion_minima": int(minimo),
    "clientes_por_persona_hora": capacidad,
    "minutos_atencion": minutos,
    "nivel_servicio": nivel,
    "espera_objetivo_min": espera,
}

with st.sidebar.expander("Evaluación del modelo"):
    semanas_prueba = st.slider(
        "Semanas de prueba (backtesting)", 4, 12, int(config_base.get("modelo", {}).get("semanas_prueba", 10))
    )

# --- Contenido principal -------------------------------------------------------

st.title("¿Cuántas personas necesitas en cada hora?")
st.markdown(
    "Sube las ventas de tu comercio y obtén el **pronóstico de clientes de la semana siguiente**, hora por "
    "hora, y **cuántas personas poner en cada franja**. Sin instalar nada. "
    "[Código y metodología en GitHub](https://github.com/Jonathanrr98/forecast-demanda-retail)."
)
if agregado is None or fuente in DEMOS:
    paso1, paso2, paso3 = st.columns(3)
    paso1.markdown("**1 · Sube tus ventas**  \nCSV o Excel exportado de la caja: una fila por venta o totales por hora.")
    paso2.markdown("**2 · Revisa y ajusta**  \nCuántos clientes atiende una persona y con cuánto margen planificar.")
    paso3.markdown("**3 · Descarga el plan**  \nExcel con el detalle por día y CSV para tu planificador de turnos.")
st.divider()

if agregado is None:
    st.info(
        "Sube tu archivo en la barra lateral, o elige una de las demos para ver un ejemplo.\n\n"
        "**Lo mínimo que hace falta:** la fecha y la hora de cada venta. Si una venta ocupa varias filas "
        "(una por producto), también el número de ticket. El separador y el orden de las columnas no "
        "importan: en la barra lateral indicas qué columna es cada dato. Se recomiendan al menos "
        "6 meses de historia.\n\n"
        "```\nFecha;Hora;Ticket\n01/03/2024;09:12;1001\n01/03/2024;09:15;1002\n```"
    )
    st.download_button(
        "Descargar un CSV de ejemplo (panadería, 5 meses)",
        (RAIZ / "datos_demo" / "ventas_ejemplo.csv").read_bytes(),
        "ventas_ejemplo.csv",
        "text/csv",
    )
    st.stop()

config_base.setdefault("modelo", {})["semanas_prueba"] = semanas_prueba
config_base["dotacion"] = config_dotacion
config = config_desde_dict(config_base, RAIZ)
nombre_demanda = config["demanda"]["nombre"]

with st.spinner("Armando la serie por hora..."):
    serie, horarios = armar_serie(agregado, config["calendario"])

semanas_totales = (serie["fecha_hora"].max() - serie["fecha_hora"].min()).days / 7


def revisar_datos() -> bool:
    """Muestra cómo se leyó el archivo. Devuelve False si no se puede seguir."""
    st.subheader("Revisa cómo se leyeron tus datos")
    st.caption("Antes de pronosticar, confirma que esto coincide con lo que sabes de tu comercio.")
    leidas = informe.get("filas_leidas", 0)
    descartadas = sum(v for k, v in informe.items() if k != "filas_leidas")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas leídas", f"{leidas:,}".replace(",", "."))
    c2.metric("Filas descartadas", f"{descartadas:,}".replace(",", "."))
    c3.metric("Semanas de historia", f"{semanas_totales:.0f}")
    c4.metric(f"{nombre_demanda.capitalize()} en total", f"{serie['tickets'].sum():,.0f}".replace(",", "."))
    st.write(
        f"Del **{serie['fecha_hora'].min():%d/%m/%Y}** al **{serie['fecha_hora'].max():%d/%m/%Y}** · "
        f"{serie['sucursal'].nunique()} sucursal(es): {', '.join(sorted(serie['sucursal'].unique()))}"
    )

    se_puede = True
    motivos = {
        "fecha_ilegible": "con fecha u hora que no se pudo leer",
        "unidades_no_positivas": "con cantidad cero o negativa (devoluciones o ajustes)",
        "cantidad_invalida": "con una cantidad vacía o que no es un número",
    }
    for clave, texto in motivos.items():
        if informe.get(clave):
            st.warning(f"Se descartaron {informe[clave]:,} filas {texto}.".replace(",", "."))
    if leidas and informe.get("fecha_ilegible", 0) > 0.05 * leidas:
        st.warning("Muchas fechas no se pudieron leer: prueba indicando el formato de fecha en la barra lateral.")
    if (agregado["fecha_hora"].dt.hour == 0).all():
        st.error(
            "Todas las ventas figuran a las 00:00: parece que la columna elegida trae solo la fecha. "
            "Si la hora está en otra columna, elige **En dos columnas** en la barra lateral. "
            "Para pronosticar por hora hace falta la hora de cada venta."
        )
        se_puede = False
    if semanas_totales < 6:
        st.error(f"Los datos cubren {semanas_totales:.1f} semanas: hacen falta al menos 6 para pronosticar.")
        se_puede = False
    elif semanas_totales < config["modelo"]["semanas_historia_minima"] + config["modelo"]["semanas_prueba"]:
        st.info(
            "Con esta historia no alcanza para evaluar el modelo con semanas de prueba: se usará el promedio "
            "de las últimas 4 semanas, que es lo más robusto con pocos datos."
        )
    abiertas = serie[serie["abierto"]]
    if se_puede and abiertas["tickets"].mean() < 1:
        st.warning(
            f"En promedio hay menos de 1 {nombre_demanda[:-1] if nombre_demanda.endswith('s') else nombre_demanda} "
            "por hora abierta: con tan poca demanda, el pronóstico va a ser poco preciso."
        )

    for local in sorted(horarios):
        st.markdown(f"**Horario detectado{f' · {local}' if len(horarios) > 1 else ''}**")
        st.dataframe(tabla_horario(horarios[local]), hide_index=True)
    st.caption(
        "El horario se detecta con las horas en que hubo ventas en al menos la mitad de las semanas. "
        "Los días de apertura habitual sin ninguna venta se tratan como cerrados."
    )
    return se_puede


if fuente == OPCION_CSV and st.session_state.get("revisado") != clave_datos:
    if revisar_datos() and st.button("Se ve bien: generar el pronóstico", type="primary"):
        st.session_state["revisado"] = clave_datos
        st.rerun()
    st.stop()
if semanas_totales < 6:
    st.error(f"Los datos cubren {semanas_totales:.1f} semanas: hacen falta al menos 6 para pronosticar.")
    st.stop()

config_modelo = {k: config[k] for k in ("calendario", "demanda", "modelo")}
with st.spinner("Evaluando modelos con backtesting y entrenando (puede tardar unos segundos)..."):
    try:
        artefacto = entrenar(serie, horarios, clave_datos, yaml.safe_dump(config_modelo, allow_unicode=True))
    except ValueError as error:
        st.error(str(error))
        st.stop()

primera_semana = pronostico.semana_por_defecto(serie)
opciones_semana = [primera_semana + pd.Timedelta(weeks=k) for k in range(3)]
semana_elegida = st.selectbox(
    "Semana a planificar",
    opciones_semana,
    format_func=lambda s: f"Semana del {s:%d/%m/%Y}"
    + (" · la siguiente a tus datos" if s == primera_semana else
       f" · {(s - primera_semana).days // 7 + 1} semanas adelante (menos precisa)"),
    help="El modelo se evaluó pronosticando la semana siguiente. Para semanas más adelante, las semanas "
    "intermedias se completan con su propio pronóstico, y el error crece.",
)
fin_datos = serie["fecha_hora"].max()
if fin_datos >= semana_elegida and fuente not in DEMOS:
    st.caption(
        f"Tus datos llegan hasta el {fin_datos:%d/%m/%Y}, dentro de esta semana. Como en la evaluación, el "
        "pronóstico usa solo lo registrado hasta el domingo anterior."
    )
with st.spinner("Pronosticando la semana..."):
    resultado = pronostico.pronosticar_serie(artefacto, serie, config, semana_elegida)

resultado = dotacion.agregar_dotacion(resultado.rename(columns={"demanda_p50": "p50", "demanda_p80": "p80"}), config_dotacion)
resultado = resultado.rename(columns={"p50": "demanda_p50", "p80": "demanda_p80"})
tabla = reportes.tabla_dotacion(resultado)
backtest = artefacto["backtest"]

sucursales = sorted(serie["sucursal"].unique())
sucursal = st.selectbox("Sucursal", sucursales) if len(sucursales) > 1 else sucursales[0]
serie_local = serie[serie["sucursal"] == sucursal]
semana = pd.Timestamp(tabla["fecha"].min())

def miles(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def porcentaje(valor: float) -> str:
    return f"{valor:.0%}".replace("%", " %")


del_local = tabla[tabla["sucursal"] == sucursal]
horas_semana = int(del_local["personas_sugeridas"].sum())
etiqueta_plan = f"P{round(cuantil * 100)}"
st.subheader(f"Plan para la semana del {semana:%d/%m/%Y}")
if fuente in DEMOS:
    st.caption(
        f"Ejemplo con datos públicos e históricos: la \"semana siguiente\" es la del {semana:%d/%m/%Y}. "
        "Para usar tus datos, elige **Subir mis ventas** en la barra lateral."
    )

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Horas-persona", miles(horas_semana),
    help=f"Horas-persona sugeridas para la semana: suma de las personas sugeridas en cada hora abierta de la semana, planificando con el {etiqueta_plan}.",
)
backtest_local = None if artefacto["backtest"] is None else artefacto["backtest"].query("sucursal == @sucursal")
if backtest_local is not None and not backtest_local.empty:
    elegido = getattr(artefacto["metodos"][sucursal], "nombre", "gradient_boosting")
    sugeridas_prueba = dotacion.calcular_personas(backtest_local[f"{elegido}_p{round(cuantil * 100)}"], config_dotacion)
    comparacion = dotacion.dotacion_fija_equivalente(backtest_local["real"], sugeridas_prueba, config_dotacion)
    semanas_eval = backtest_local["semana"].nunique()
    plan_h = comparacion["plan"]["horas_persona_sugeridas"] / semanas_eval
    fija_h = comparacion["fija"]["horas_persona_sugeridas"] / semanas_eval
    fijas = comparacion["personas_fijas"]
    c2.metric(
        f"Vs. {fijas} fijas", f"{(plan_h - fija_h) / fija_h:+.0%}".replace("%", " %").replace("-", "−"),
        help=(
            "Diferencia de horas-persona frente a una dotación fija. "
            f"En las {semanas_eval} semanas de prueba, la dotación fija más chica que quedó corta en igual o "
            f"menos horas que el plan fue poner {fijas} personas siempre: {miles(fija_h)} horas-persona por "
            f"semana. El plan sugerido usó {miles(plan_h)}."
        ),
    )
    c3.metric(
        "Horas cortas", porcentaje(comparacion["plan"]["porcentaje_horas_con_faltante"]),
        delta=f"{fijas} fijas: {porcentaje(comparacion['fija']['porcentaje_horas_con_faltante'])}",
        delta_color="off",
        delta_arrow="off",
        help="Horas con personal insuficiente: proporción de horas de las semanas de prueba en que el plan dejó menos personas de las que hacían falta según la demanda real.",
    )
    if costo_hora > 0:
        diferencia = (fija_h - plan_h) * costo_hora
        c4.metric(
            "Ahorro semanal" if diferencia >= 0 else "Costo extra semanal", f"$ {miles(abs(diferencia))}",
            help=f"Diferencia de horas-persona por semana frente a {fijas} personas fijas, por el costo de una hora.",
        )
    else:
        c4.metric("Pico de personas", int(del_local["personas_sugeridas"].max()),
                  help="Máximo de personas a la vez en la semana. Indica el costo de una hora de trabajo en la barra lateral para ver el ahorro en dinero.")
else:
    c2.metric("Vs. dotación fija", "—", help="Hace falta más historia para evaluar el plan con semanas de prueba.")
    c3.metric("Horas cortas", "—", help="Hace falta más historia para evaluar el plan con semanas de prueba.")
    c4.metric("Pico de personas", int(del_local["personas_sugeridas"].max()))

pestana_dotacion, pestana_demanda, pestana_modelo, pestana_descargas = st.tabs(
    ["👥 Dotación sugerida", "📅 Patrón de demanda", "🎯 Precisión del modelo", "⬇️ Descargas"]
)

# Dotación -----------------------------------------------------------------------
with pestana_dotacion:
    st.markdown("**Turnos sugeridos**")
    texto_cambios = st.text_input(
        "Hora en que empieza cada turno nuevo",
        value=", ".join(str(h) for h in reportes.cambios_de_turno_por_defecto(del_local)),
        help="Por ejemplo 13 para un turno de mañana y otro de tarde, o 12, 16 para tres turnos.",
    )
    cambios = leer_cambios_de_turno(texto_cambios)
    turnos = reportes.dotacion_por_turno(del_local, cambios)
    turnos["celda"] = [f"{h} · {p} {'persona' if p == 1 else 'personas'}" for h, p in zip(turnos["horario"], turnos["personas"])]
    grilla_turnos = turnos.pivot(index=["fecha", "dia"], columns="turno", values="celda").fillna("—")
    grilla_turnos.columns = [f"Turno {t}" for t in grilla_turnos.columns]
    grilla_turnos = grilla_turnos.reset_index().drop(columns="fecha").rename(columns={"dia": "Día"})
    st.dataframe(grilla_turnos, hide_index=True, width="stretch")
    con_turnos = int(turnos["horas_persona_turno"].sum())
    por_hora = int(turnos["horas_persona_por_hora"].sum())
    st.caption(
        f"Cada turno lleva las personas de su hora más exigente, así ninguna hora queda corta: "
        f"{miles(con_turnos)} horas-persona en la semana, "
        f"{porcentaje((con_turnos - por_hora) / por_hora) if por_hora else '0 %'} más que ajustar hora a hora "
        f"({miles(por_hora)}). Sumar refuerzos solo en las horas pico acerca el costo al plan por hora."
    )

    st.markdown("**Resumen por día**")
    resumen = reportes.resumen_por_dia(del_local)
    st.dataframe(
        resumen.drop(columns=["sucursal"]).rename(
            columns={
                "fecha": "Fecha", "dia": "Día", "horas_abiertas": "Horas abiertas", "abre": "Abre",
                "cierra": "Cierra", "demanda_total_p50": f"{nombre_demanda.capitalize()} (P50)",
                "demanda_total_p80": f"{nombre_demanda.capitalize()} (P80)",
                "horas_persona": "Horas-persona", "maximo_personas": "Máximo de personas",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    fechas = list(del_local["fecha"].unique())
    dia = st.selectbox(
        "Detalle por hora",
        fechas,
        format_func=lambda f: f"{graficos.NOMBRES_DIA[pd.Timestamp(f).day_of_week]} {pd.Timestamp(f):%d/%m}",
    )
    fig = graficos.dotacion_dia(
        del_local[del_local["fecha"] == dia],
        titulo=f"De la demanda a las personas · {graficos.NOMBRES_DIA[pd.Timestamp(dia).day_of_week]} {pd.Timestamp(dia):%d/%m/%Y}",
        nombre=nombre_demanda,
        cuantil=f"P{round(cuantil * 100)}",
    )
    st.pyplot(fig, width="stretch")

    if backtest is not None:
        st.subheader("¿Cuánto cuesta equivocarse?")
        st.caption(
            "Sobre las semanas de prueba: la dotación de cada plan frente a la que realmente hacía falta "
            "(la misma regla aplicada a la demanda real)."
        )
        prueba = backtest[backtest["sucursal"] == sucursal]
        elegido = getattr(artefacto["metodos"][sucursal], "nombre", "gradient_boosting")
        n = len(prueba)
        tipica = int(np.median(dotacion.calcular_personas(prueba[f"{elegido}_p80"], config_dotacion)))
        planes = {
            f"Fijo: {max(tipica - 1, 1)} personas siempre": np.full(n, max(tipica - 1, 1)),
            f"Fijo: {tipica} personas siempre": np.full(n, tipica),
            "Pronóstico P50": dotacion.calcular_personas(prueba[f"{elegido}_p50"], config_dotacion),
            "Pronóstico P80": dotacion.calcular_personas(prueba[f"{elegido}_p80"], config_dotacion),
        }
        costos = pd.DataFrame(
            {nombre: dotacion.costo_de_equivocarse(prueba["real"], s, config_dotacion) for nombre, s in planes.items()}
        ).T
        st.dataframe(
            costos[["horas_persona_sugeridas", "horas_persona_de_mas", "horas_con_faltante", "porcentaje_horas_con_faltante"]]
            .rename(columns={
                "horas_persona_sugeridas": "Horas-persona", "horas_persona_de_mas": "Horas-persona de más",
                "horas_con_faltante": "Horas con faltante", "porcentaje_horas_con_faltante": "% de horas con faltante",
            })
            .style.format({
                "Horas-persona": "{:,.0f}", "Horas-persona de más": "{:,.0f}",
                "Horas con faltante": "{:,.0f}", "% de horas con faltante": "{:.1%}",
            }),
            width="stretch",
        )

# Demanda ------------------------------------------------------------------------
with pestana_demanda:
    abiertas = serie_local[serie_local["abierto"]]
    d1, d2, d3 = st.columns(3)
    d1.metric("Semanas de historia", (serie_local["fecha_hora"].max() - serie_local["fecha_hora"].min()).days // 7,
              help=f"Del {serie_local['fecha_hora'].min():%d/%m/%Y} al {serie_local['fecha_hora'].max():%d/%m/%Y}")
    d2.metric(f"{nombre_demanda.capitalize()} en total", miles(serie_local["tickets"].sum()))
    d3.metric(f"{nombre_demanda.capitalize()} por hora abierta", f"{abiertas['tickets'].mean():.1f}".replace(".", ","))
    st.pyplot(graficos.mapa_calor(serie_local, nombre=nombre_demanda), width="stretch")
    izquierda, derecha = st.columns([1, 2])
    with izquierda:
        st.markdown("**Horario detectado en los datos**")
        st.dataframe(tabla_horario(horarios[sucursal]), hide_index=True, width="stretch")
    with derecha:
        cerrados = sorted(serie_local.loc[serie_local["en_horario"] & serie_local["cerrado"], "fecha"].dt.date.unique())
        st.markdown("**Días de apertura habitual sin ventas (se tratan como cerrados)**")
        st.write(", ".join(f"{d:%d/%m/%Y}" for d in cerrados) or "Ninguno.")
    st.pyplot(graficos.demanda_semanal(serie_local, nombre=nombre_demanda), width="stretch")

# Modelo -------------------------------------------------------------------------
with pestana_modelo:
    metodo_elegido = getattr(artefacto["metodos"][sucursal], "nombre", "")
    if backtest is None:
        st.warning(
            "No hay historia suficiente para evaluar los modelos con backtesting: se usa el promedio "
            "de las últimas 4 semanas, que es el método más robusto con pocos datos."
        )
    else:
        metricas = artefacto["metricas"][sucursal]
        nombres = {
            "naive_estacional": "Misma hora, semana anterior",
            "promedio_4sem": "Promedio de 4 semanas",
            "gradient_boosting": "Gradient boosting (modelo)",
        }
        st.markdown(
            f"Backtesting con origen móvil sobre las últimas **{semanas_prueba} semanas**: cada semana se "
            "pronosticó entera con lo que se sabía el domingo anterior. "
            f"Método elegido automáticamente: **{nombres.get(metodo_elegido, metodo_elegido)}** (menor WAPE)."
        )
        st.dataframe(
            metricas.rename(index=nombres).style.format({"MAE": "{:.2f}", "WAPE": "{:.1%}", "cobertura_P80": "{:.1%}"}),
            width="stretch",
        )
        st.caption(
            "MAE: error promedio por hora. WAPE: error total sobre demanda total. "
            "Cobertura P80: proporción de horas en que la demanda real no superó el P80 (lo ideal, cerca de 80 %)."
        )
        prueba = backtest[backtest["sucursal"] == sucursal]
        semanas = sorted(prueba["semana"].unique())
        mediana = evaluacion.semana_mediana(prueba, metodo_elegido)
        semana_grafico = st.select_slider(
            "Semana de prueba", options=semanas, value=mediana, format_func=lambda s: f"{pd.Timestamp(s):%d/%m/%Y}"
        )
        grafico = prueba[prueba["semana"] == semana_grafico].rename(
            columns={f"{metodo_elegido}_p50": "p50", f"{metodo_elegido}_p80": "p80"}
        )
        fin = pd.Timestamp(semana_grafico) + pd.Timedelta(days=6)
        st.pyplot(
            graficos.real_vs_pronostico(
                grafico, nombre=nombre_demanda,
                titulo=f"Real frente al pronóstico · semana del {pd.Timestamp(semana_grafico):%d/%m} al {fin:%d/%m/%Y}",
            ),
            width="stretch",
        )

# Descargas ----------------------------------------------------------------------
with pestana_descargas:
    st.markdown(
        "**`dotacion_semanal.xlsx`**: resumen por día, turnos y una hoja por día con el detalle por hora.\n\n"
        "**`dotacion_sugerida.csv`**: una fila por franja horaria abierta, con las columnas "
        "`sucursal, fecha, hora, demanda_p50, demanda_p80, personas_sugeridas, metodo`. "
        "Pensado para cargarlo en un planificador de turnos."
    )
    st.download_button(
        "Descargar CSV", tabla.to_csv(index=False).encode("utf-8"), "dotacion_sugerida.csv", "text/csv"
    )
    st.download_button(
        "Descargar Excel semanal",
        excel_en_memoria(resultado, f"Dotación sugerida · semana del {semana:%d/%m/%Y}", cambios, cuantil),
        "dotacion_semanal.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.markdown(
        "**`mi_comercio.yaml`**: la configuración que usaste aquí (columnas, calendario, dotación y turnos). "
        "Sirve para correr lo mismo con la línea de comandos, por ejemplo una vez por semana, "
        "sin volver a elegir nada."
    )
    st.download_button(
        "Descargar configuración", configuracion_para_descargar(cambios).encode("utf-8"),
        "mi_comercio.yaml", "text/yaml",
    )
    st.dataframe(tabla, hide_index=True, width="stretch")

plt.close("all")
st.caption(
    "Los parámetros de capacidad son supuestos: en un comercio real conviene medirlos en la operación. "
    "Datos de las demos: Online Retail II (UCI, CC BY 4.0) y The Bread Basket (OpenML, CC0)."
)
