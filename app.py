"""App web para probar el pronóstico de demanda y la dotación sugerida.

    streamlit run app.py

Permite usar las dos demos o subir el CSV de ventas de un comercio, ajustar
los parámetros de dotación y descargar el CSV y el Excel resultantes.
"""

import io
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
OPCION_CSV = "Subir mis ventas (CSV)"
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


@st.cache_data(show_spinner=False)
def leer_csv_subido(contenido: bytes) -> pd.DataFrame:
    # sep=None detecta el separador (coma, punto y coma, tabulación).
    return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python")


@st.cache_data(show_spinner=False)
def agregado_desde_csv(contenido: bytes, columnas: dict, formato_fecha: str | None) -> pd.DataFrame:
    crudo = leer_csv_subido(contenido)
    transacciones = validar_transacciones(csv_generico.convertir(crudo, columnas, formato_fecha or None))
    return datos.agregar_por_hora(transacciones)


@st.cache_data(show_spinner=False)
def armar_serie(agregado: pd.DataFrame, config_calendario: dict):
    return datos.construir_serie(agregado, config_calendario)


@st.cache_resource(show_spinner=False)
def entrenar(_serie: pd.DataFrame, _horarios: dict, clave: str, config_texto: str) -> dict:
    """Backtesting y entrenamiento. `clave` y `config_texto` identifican la caché."""
    config = config_desde_dict(yaml.safe_load(config_texto), RAIZ)
    return pronostico.entrenar_serie(_serie, _horarios, config)


def excel_en_memoria(resultado: pd.DataFrame, titulo: str) -> bytes:
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = reportes.escribir_excel(resultado, Path(carpeta) / "dotacion.xlsx", titulo=titulo)
        return ruta.read_bytes()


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
    archivo = st.sidebar.file_uploader("Archivo CSV con una fila por venta o por ticket", type=["csv"])
    st.sidebar.caption(
        "Hace falta, como mínimo, la fecha y hora de cada venta y el número de ticket. "
        "Se recomiendan al menos 6 meses de historia."
    )
    if archivo is None:
        agregado = None
    else:
        contenido = archivo.getvalue()
        crudo = leer_csv_subido(contenido)
        columnas_csv = list(crudo.columns)
        st.sidebar.markdown("**¿Qué columna es cada dato?**")
        separadas = st.sidebar.radio(
            "Fecha y hora", ["En una sola columna", "En dos columnas"], horizontal=True
        ) == "En dos columnas"
        columnas = {}
        if separadas:
            columnas["fecha"] = st.sidebar.selectbox("Columna de fecha", columnas_csv)
            columnas["hora"] = st.sidebar.selectbox("Columna de hora", columnas_csv, index=min(1, len(columnas_csv) - 1))
        else:
            columnas["fecha_hora"] = st.sidebar.selectbox("Columna de fecha y hora", columnas_csv)
        columnas["ticket_id"] = st.sidebar.selectbox("Columna de número de ticket", columnas_csv)
        sucursal = st.sidebar.selectbox("Columna de sucursal (opcional)", [NINGUNA] + columnas_csv)
        if sucursal != NINGUNA:
            columnas["sucursal"] = sucursal
        formato_fecha = st.sidebar.text_input(
            "Formato de fecha (opcional)", placeholder="%d/%m/%Y %H:%M",
            help="Déjelo vacío para detectarlo solo. Use %d día, %m mes, %Y año, %H hora, %M minutos.",
        )
        try:
            agregado = agregado_desde_csv(contenido, columnas, formato_fecha)
        except Exception as error:  # el mensaje se muestra a quien subió el archivo
            st.sidebar.error(f"No se pudo leer el archivo: {error}")
            agregado = None
        clave_datos = f"csv-{hash(contenido)}-{columnas}-{formato_fecha}"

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

st.title("Pronóstico de demanda por hora y dotación sugerida")
st.markdown(
    "Pronostica cuántos clientes van a llegar en cada hora de la semana siguiente y lo traduce en "
    "**cuántas personas hacen falta en cada franja**. "
    "[Código y metodología en GitHub](https://github.com/Jonathanrr98/forecast-demanda-retail)."
)

if agregado is None:
    st.info(
        "Suba un CSV de ventas en la barra lateral, o elija una de las demos.\n\n"
        "Formato mínimo: una fila por venta (o por producto vendido) con la fecha y hora y el número de "
        "ticket. El separador y el orden de las columnas no importan: en la barra lateral se indica qué "
        "columna es cada dato.\n\n"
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
if semanas_totales < 6:
    st.error(f"Los datos cubren {semanas_totales:.1f} semanas: hacen falta al menos 6 para pronosticar.")
    st.stop()

config_modelo = {k: config[k] for k in ("calendario", "demanda", "modelo")}
with st.spinner("Evaluando modelos con backtesting y entrenando (puede tardar unos segundos)..."):
    try:
        artefacto = entrenar(serie, horarios, clave_datos, yaml.safe_dump(config_modelo, allow_unicode=True))
        resultado = pronostico.pronosticar_serie(artefacto, serie, config)
    except ValueError as error:
        st.error(str(error))
        st.stop()

resultado = dotacion.agregar_dotacion(resultado.rename(columns={"demanda_p50": "p50", "demanda_p80": "p80"}), config_dotacion)
resultado = resultado.rename(columns={"p50": "demanda_p50", "p80": "demanda_p80"})
tabla = reportes.tabla_dotacion(resultado)
backtest = artefacto["backtest"]

sucursales = sorted(serie["sucursal"].unique())
sucursal = st.selectbox("Sucursal", sucursales) if len(sucursales) > 1 else sucursales[0]
serie_local = serie[serie["sucursal"] == sucursal]
abiertas = serie_local[serie_local["abierto"]]
semana = pd.Timestamp(tabla["fecha"].min())

c1, c2, c3, c4 = st.columns(4)
semanas_historia = (serie_local["fecha_hora"].max() - serie_local["fecha_hora"].min()).days // 7
c1.metric("Semanas de historia", f"{semanas_historia}", help=f"Del {serie_local['fecha_hora'].min():%d/%m/%Y} al {serie_local['fecha_hora'].max():%d/%m/%Y}")
c2.metric(f"{nombre_demanda.capitalize()} en total", f"{serie_local['tickets'].sum():,.0f}".replace(",", "."))
c3.metric(f"{nombre_demanda.capitalize()} por hora abierta", f"{abiertas['tickets'].mean():.1f}".replace(".", ","))
c4.metric("Semana pronosticada", f"{semana:%d/%m/%Y}")

pestana_dotacion, pestana_demanda, pestana_modelo, pestana_descargas = st.tabs(
    ["👥 Dotación sugerida", "📅 Patrón de demanda", "🎯 Precisión del modelo", "⬇️ Descargas"]
)

# Dotación -----------------------------------------------------------------------
with pestana_dotacion:
    del_local = tabla[tabla["sucursal"] == sucursal]
    resumen = reportes.resumen_por_dia(del_local)
    st.subheader(f"Semana del {semana:%d/%m/%Y}")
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
    st.pyplot(graficos.mapa_calor(serie_local, nombre=nombre_demanda), width="stretch")
    izquierda, derecha = st.columns([1, 2])
    with izquierda:
        st.markdown("**Horario detectado en los datos**")
        st.dataframe(datos.resumen_horario(horarios[sucursal]), hide_index=True, width="stretch")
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
        "**`dotacion_sugerida.csv`**: una fila por franja horaria abierta, con las columnas "
        "`sucursal, fecha, hora, demanda_p50, demanda_p80, personas_sugeridas, metodo`. "
        "Pensado para cargarlo en un planificador de turnos."
    )
    st.download_button(
        "Descargar CSV", tabla.to_csv(index=False).encode("utf-8"), "dotacion_sugerida.csv", "text/csv"
    )
    st.download_button(
        "Descargar Excel semanal",
        excel_en_memoria(resultado, f"Dotación sugerida · semana del {semana:%d/%m/%Y}"),
        "dotacion_semanal.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.dataframe(tabla, hide_index=True, width="stretch")

plt.close("all")
st.caption(
    "Los parámetros de capacidad son supuestos: en un comercio real conviene medirlos en la operación. "
    "Datos de las demos: Online Retail II (UCI, CC BY 4.0) y The Bread Basket (OpenML, CC0)."
)
