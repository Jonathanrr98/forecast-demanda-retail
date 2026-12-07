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

import altair as alt
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from forecast_demanda import (
    datos, dotacion, evaluacion, eventos, fechas_especiales, graficos, productos, pronostico, reportes, resumen,
)
from forecast_demanda.adaptadores import csv_generico
from forecast_demanda.config import config_desde_dict
from forecast_demanda.esquema import validar_transacciones

RAIZ = Path(__file__).resolve().parent
DEMOS = {
    "Ejemplo: panadería (Edimburgo)": "panaderia_edimburgo",
    "Ejemplo: tienda online (Reino Unido)": "demo_uci",
}
DESCRIPCION_DEMO = {
    "panaderia_edimburgo": "una panadería de Edimburgo, entre octubre de 2016 y abril de 2017",
    "demo_uci": "una tienda online del Reino Unido, entre 2009 y 2011",
}
PLANES = {0.5: "Plan ajustado", 0.8: "Plan con margen", 0.9: "Plan prudente"}
NOMBRES_METODO = {
    "naive_estacional": "Repetir la semana anterior",
    "promedio_4sem": "Promedio de las últimas 4 semanas",
    "gradient_boosting": "Modelo de aprendizaje automático",
}
OPCION_CSV = "Subir mis ventas (CSV o Excel)"
POR_VENTA = "Una fila por venta o por ticket"
POR_HORA = "Totales por hora"
CADA_FILA = "(cada fila es una venta)"
TTL = 3600  # segundos que se guardan en memoria los datos subidos
NINGUNA = "(ninguna)"
PAISES = {
    "UY": "Uruguay", "AR": "Argentina", "BR": "Brasil", "CL": "Chile", "CO": "Colombia", "EC": "Ecuador",
    "ES": "España", "MX": "México", "PE": "Perú", "PY": "Paraguay", "GB": "Reino Unido", "US": "Estados Unidos",
}
# Datos por producto de las demos, para la pestaña "Qué se vende y cuándo".
DEMO_PRODUCTOS = {
    "panaderia_edimburgo": (
        "ventas_ejemplo.csv",
        {"fecha": "Fecha", "hora": "Hora", "ticket_id": "Ticket", "producto": "Producto"},
        "%d/%m/%Y %H:%M",
    ),
    "demo_uci": (
        "demo_uci_productos.parquet",
        {"fecha_hora": "InvoiceDate", "ticket_id": "Invoice", "producto": "StockCode", "descripcion": "Description",
         "cantidad": "Quantity", "importe": "Importe", "lugar": "Country"},
        None,
    ),
}
COLUMNAS_PRODUCTO = {
    "producto": "Producto o código",
    "descripcion": "Descripción del producto",
    "familia": "Familia o categoría",
    "cantidad": "Cantidad vendida",
    "importe": "Importe de la línea",
    "precio": "Precio unitario",
}
USAR_FECHAS = {
    "auto": "Solo si mejoran el pronóstico (recomendado)",
    True: "Siempre",
    False: "Nunca",
}

st.set_page_config(page_title="Pronóstico de demanda y dotación", page_icon="📊", layout="wide")
# En el celular: título más chico y las tarjetas de a dos, en lugar de una debajo de otra.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        h1 { font-size: 1.9rem !important; }
        .st-key-tarjetas [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; flex-direction: row !important; gap: 0.5rem 1rem !important; }
        .st-key-tarjetas [data-testid="stColumn"] { flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important; width: calc(50% - 1rem) !important; }
        .st-key-tarjetas [data-testid="stMetricValue"] { font-size: 1.7rem !important; }
    }
    .st-key-tarjetas [data-testid="stMetricLabel"] p { white-space: normal !important; overflow: visible !important; }
    @media (max-width: 640px) {
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=10)
def tabla_con_variables(serie: pd.DataFrame, config_texto: str) -> pd.DataFrame:
    """La serie con las variables del modelo, para medir el efecto de eventos pasados."""
    return pronostico._con_features(serie, config_desde_dict(yaml.safe_load(config_texto), RAIZ))


@st.cache_data(show_spinner=False, ttl=TTL, max_entries=10)
def ventas_por_producto(clave: str, contenido: bytes | None, nombre: str, columnas: dict, formato: str | None):
    """Ventas en el formato de `productos.py`. `clave` identifica la caché (demo o archivo)."""
    if contenido is None:
        ruta = RAIZ / "datos_demo" / nombre
        crudo = pd.read_parquet(ruta) if nombre.endswith(".parquet") else pd.read_csv(ruta, sep=";")
    else:
        crudo = leer_archivo(contenido, nombre)
    return productos.preparar(crudo, columnas, formato or None)


def barras(tabla: pd.DataFrame, etiqueta: str, valor: str, titulo: str, formato: str = ",.0f"):
    """Barras horizontales ordenadas de mayor a menor."""
    return (
        alt.Chart(tabla)
        .mark_bar(color=graficos.RAMPA_NARANJA[3], cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{valor}:Q", title=titulo, axis=alt.Axis(format=formato)),
            y=alt.Y(f"{etiqueta}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
            tooltip=[alt.Tooltip(f"{etiqueta}:N", title="Nombre"), alt.Tooltip(f"{valor}:Q", title=titulo, format=formato)],
        )
        .properties(height=alt.Step(26))  # una fila de 26 px por barra: entran todas las etiquetas
    )


def editor_de_eventos() -> pd.DataFrame:
    """Sección para cargar eventos cerca del local. Devuelve la tabla ya validada."""
    st.caption(
        "Partidos, recitales, ferias, obras o promociones que cambian la cantidad de clientes. Carga los de la "
        "semana a planificar y, si puedes, también los pasados: con al menos 2 días de eventos del mismo tipo en tu "
        "historial, la app mide su efecto en tus datos. Si no, usa el impacto que indiques, como ajuste manual."
    )
    subido = st.file_uploader(
        "Subir eventos (CSV)", type=["csv"], key="eventos_csv",
        help="Columnas: fecha, hora_inicio, hora_fin, nombre, tipo, impacto. Descarga la plantilla para ver un ejemplo.",
    )
    if subido is not None:
        inicial = pd.read_csv(subido, sep=None, engine="python")
    else:
        inicial = pd.DataFrame({c: pd.Series(dtype="object") for c in eventos.COLUMNAS})
    inicial = inicial.reindex(columns=eventos.COLUMNAS)
    inicial["fecha"] = pd.to_datetime(inicial["fecha"], errors="coerce")
    for columna in ("hora_inicio", "hora_fin"):
        inicial[columna] = pd.to_numeric(inicial[columna], errors="coerce").astype("Int64")
    for columna in ("nombre", "tipo", "impacto"):
        inicial[columna] = inicial[columna].astype("object")
    editados = st.data_editor(
        inicial,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        key=f"editor_eventos_{subido.file_id if subido is not None else 'vacio'}",
        column_config={
            "fecha": st.column_config.DateColumn("Fecha", format="DD/MM/YYYY", required=True),
            "hora_inicio": st.column_config.NumberColumn("Desde (h)", min_value=0, max_value=23, step=1,
                                                         help="Hora de inicio, por ejemplo 18."),
            "hora_fin": st.column_config.NumberColumn("Hasta (h)", min_value=1, max_value=24, step=1,
                                                      help="Hora de fin, por ejemplo 21 (afecta 18, 19 y 20 h)."),
            "nombre": st.column_config.TextColumn("Nombre", help="Por ejemplo: Clásico en el estadio."),
            "tipo": st.column_config.SelectboxColumn("Tipo", options=list(eventos.TIPOS), default="otro"),
            "impacto": st.column_config.SelectboxColumn(
                "Impacto (opcional)",
                options=list(eventos.IMPACTOS) + ["+10 %", "+20 %", "+30 %", "+50 %", "-10 %", "-20 %", "-30 %", "-50 %"],
                help="Cuánto esperas que cambie la cantidad de clientes. Solo se usa si no hay eventos parecidos en "
                "tu historial para medirlo. Por ejemplo, 'algo más' suma un 15 %.",
            ),
        },
    )
    st.download_button(
        "Descargar plantilla de eventos (CSV)", eventos.PLANTILLA.to_csv(index=False).encode("utf-8"),
        "plantilla_eventos.csv", "text/csv",
    )
    try:
        return eventos.normalizar(editados)
    except ValueError as error:
        st.error(str(error))
        return eventos.normalizar(None)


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
    "producto": ["producto", "articulo", "artículo", "item", "sku", "codigo", "código", "stockcode", "product"],
    "descripcion": ["descrip", "detalle", "nombre del producto"],
    "familia": ["familia", "categor", "rubro", "departamento", "grupo", "family"],
    "unidades": ["cantidad", "unidades", "qty", "quantity", "cant"],
    "importe": ["importe", "monto", "subtotal", "total", "amount"],
    "precio": ["precio", "price", "unitario"],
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


def grilla_personas(plan: pd.DataFrame, etiquetas: dict | None = None):
    """Tabla día × hora con las personas sugeridas, coloreada como un mapa de calor.

    Va como tabla y no como imagen para que se lea bien en el celular (se
    desplaza de costado en lugar de achicarse).
    """
    plan = plan.assign(fecha=pd.to_datetime(plan["fecha"]))
    lunes = plan["fecha"].min() - pd.Timedelta(days=plan["fecha"].min().day_of_week)
    dias = pd.date_range(lunes, periods=7, freq="D")
    horas = list(range(int(plan["hora"].min()), int(plan["hora"].max()) + 1))
    grilla = plan.pivot_table(index="fecha", columns="hora", values="personas_sugeridas", aggfunc="max")
    grilla = grilla.reindex(index=dias, columns=horas)
    # Los días con fechas especiales llevan su ícono (por ejemplo "Jue 01/01 🎉").
    iconos = {d: " ".join(dict.fromkeys(m.split(" ")[0] for m in marcas)) for d, marcas in (etiquetas or {}).items()}
    grilla.index = [f"{graficos.NOMBRES_DIA[d.day_of_week][:3]} {d:%d/%m} {iconos.get(d, '')}".strip() for d in dias]
    grilla.columns = [f"{h} h" for h in horas]
    mapa = LinearSegmentedColormap.from_list("naranjas", graficos.RAMPA_NARANJA)
    maximo = max(float(np.nanmax(grilla.to_numpy(dtype=float))), 1.0)
    # Se muestran textos (vacío si está cerrado) y se colorea con los números.
    textos = grilla.map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    if "evento" in plan and plan["evento"].astype(bool).any():
        # Las horas con un evento llevan su ícono al lado del número (por ejemplo "3 ⚽").
        iconos_hora = plan[plan["evento"].astype(bool)].assign(icono=lambda t: t["evento"].str.split(" ").str[0])
        iconos_hora = iconos_hora.pivot_table(index="fecha", columns="hora", values="icono", aggfunc="first")
        iconos_hora = iconos_hora.reindex(index=dias, columns=horas)
        iconos_hora.index, iconos_hora.columns = textos.index, textos.columns
        textos = textos.where(iconos_hora.isna(), textos + " " + iconos_hora.fillna(""))
    return textos.style.background_gradient(
        cmap=mapa, gmap=grilla.fillna(0).to_numpy(), vmin=0, vmax=maximo, axis=None, text_color_threshold=0.45
    ).map(lambda v: f"background-color: {graficos.FONDO_VACIO}" if v == "" else "")


def excel_en_memoria(
    resultado: pd.DataFrame, titulo: str, cambios: list[int], cuantil: float,
    nombre: str, etiquetas: dict, notas: list[str],
) -> bytes:
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = reportes.escribir_excel(
            resultado, Path(carpeta) / "dotacion.xlsx", titulo=titulo, cambios_de_turno=cambios, cuantil=cuantil,
            nombre_demanda=nombre, etiquetas=etiquetas, notas=notas,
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
        propia = {**propia, "dotacion": dotacion_yaml, "fechas_especiales": config_base["fechas_especiales"]}
        propia["calendario"] = {**propia.get("calendario", {}), **config_base["calendario"]}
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
            "fechas_especiales": config_base["fechas_especiales"],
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
fuente = st.sidebar.radio(
    "Datos", list(DEMOS) + [OPCION_CSV],
    help="Los ejemplos usan datos públicos para que veas cómo funciona. Para tu propio plan, elige "
    "Subir mis ventas.",
)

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
        columnas_producto = None
        if tipo == POR_VENTA:
            with st.sidebar.expander("Columnas de producto (opcional)"):
                st.caption("Para la pestaña **Qué se vende y cuándo**. Con el producto alcanza; el resto suma detalle.")
                elegidas = {}
                opciones_producto = [NINGUNA] + columnas_archivo
                ocupadas = tuple(columnas.values())
                for clave, etiqueta in COLUMNAS_PRODUCTO.items():
                    pista = adivinar(columnas_archivo, "unidades" if clave == "cantidad" else clave, ocupadas)
                    valor = st.selectbox(etiqueta, opciones_producto, index=indice(opciones_producto, pista), key=f"col_{clave}")
                    if valor != NINGUNA:
                        elegidas[clave] = valor
                        ocupadas += (valor,)
                if elegidas.get("producto") or elegidas.get("descripcion"):
                    columnas_producto = {
                        **{k: v for k, v in columnas.items() if k in ("fecha", "hora", "fecha_hora", "ticket_id")},
                        **elegidas,
                        **({"lugar": columnas["sucursal"]} if "sucursal" in columnas else {}),
                    }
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

with st.sidebar.expander("Calendario y fechas especiales", expanded=fuente not in DEMOS):
    calendario_base = config_base.setdefault("calendario", {})
    pais_inicial = calendario_base.get("pais_feriados") or "UY"
    pais = st.selectbox(
        "País para feriados", list(PAISES), index=indice(list(PAISES), pais_inicial),
        format_func=lambda c: f"{PAISES[c]} ({c})",
        help="Se usan los feriados oficiales de ese país. Por ejemplo, Uruguay marca el 1 de mayo y el 25 de agosto.",
    )
    if pais != pais_inicial:
        calendario_base.pop("subdivision_feriados", None)
    calendario_base["pais_feriados"] = pais
    calendario_base["cierra_en_feriados"] = st.checkbox(
        "El comercio cierra en feriados", value=calendario_base.get("cierra_en_feriados", True),
        help="Márcalo si el local no abre en feriados. Si abre algunos, desmárcalo: los días sin ventas "
        "se detectan como cerrados igual.",
    )
    sugeridas = fechas_especiales.opciones(None, pais)["comerciales"]
    comerciales = st.multiselect(
        "Fechas comerciales", fechas_especiales.VARIABLES_COMERCIALES, default=sugeridas,
        format_func=lambda v: fechas_especiales.ETIQUETAS[v],
        help="Fechas del año en que mucha gente compra distinto. Por ejemplo, la semana previa a Navidad o los "
        "días en que se cobra el sueldo. Vienen marcadas las habituales del país.",
    )
    dias_cobro = st.slider(
        "Días de cobro del mes", 1, 31, (1, 5),
        help="Los días del mes en que la mayoría de tus clientes cobra el sueldo. Por ejemplo, del 1 al 5.",
    ) if "dia_cobro" in comerciales else (1, 5)
    usar_fechas = st.radio(
        "Usar feriados y fechas comerciales en el pronóstico", list(USAR_FECHAS), format_func=USAR_FECHAS.get,
        help="Con la opción recomendada, la app prueba el pronóstico con y sin estas fechas en tus semanas "
        "pasadas y las usa solo si se equivoca menos. Siempre se marcan en el plan para que las revises.",
    )
    config_base["fechas_especiales"] = {
        "usar": usar_fechas, "comerciales": comerciales, "dias_cobro": list(dias_cobro),
    }

with st.sidebar.expander("Personal", expanded=True):
    actual = {**config_desde_dict({}, RAIZ)["dotacion"], **config_base.get("dotacion", {})}
    metodo = st.radio(
        "Método",
        ["capacidad", "erlang_c"],
        index=0 if actual["metodo"] == "capacidad" else 1,
        format_func=lambda m: "Clientes por persona" if m == "capacidad" else "Con tiempo de espera",
        help="Clientes por persona: si una persona atiende 6 por hora y llegan 14, hacen falta 3. "
        "Con tiempo de espera: calcula cuántas personas hacen falta para que casi nadie espere más de "
        "unos minutos (método Erlang C, el de los centros de atención).",
    )
    cuantil = st.radio(
        "Tipo de plan", [0.5, 0.8, 0.9], index=1, format_func=lambda q: PLANES[q].replace("Plan ", "").capitalize(),
        help="Ajustado: para la cantidad de clientes más probable; usa menos horas, pero queda corto más "
        "seguido. Con margen (recomendado): alcanza en unas 8 de cada 10 horas. Prudente: alcanza en unas "
        "9 de cada 10, con más horas de trabajo.",
    )
    minimo = st.number_input(
        "Mínimo de personas por hora", 0, 20, int(actual["dotacion_minima"]),
        help="Aunque no llegue nadie, el local necesita al menos esta cantidad. Por ejemplo, 1 para abrir y cerrar caja.",
    )
    if metodo == "capacidad":
        capacidad = st.number_input(
            "Clientes que atiende una persona por hora", 1, 200, int(actual["clientes_por_persona_hora"]),
            help="Por ejemplo, si cada venta lleva unos 10 minutos, una persona atiende unos 6 por hora.",
        )
        minutos, nivel, espera = actual["minutos_atencion"], actual["nivel_servicio"], actual["espera_objetivo_min"]
    else:
        capacidad = actual["clientes_por_persona_hora"]
        minutos = st.number_input(
            "Minutos de atención por cliente", 0.5, 60.0, float(actual["minutos_atencion"]), step=0.5,
            help="Cuánto dura en promedio atender a un cliente. Por ejemplo, 3 minutos en un mostrador.",
        )
        nivel = st.slider(
            "Clientes que esperan menos que el objetivo", 0.5, 0.99, float(actual["nivel_servicio"]), 0.01,
            format="%.2f", help="0,80 quiere decir que 8 de cada 10 clientes esperan menos que el tiempo de abajo.",
        )
        espera = st.number_input(
            "Espera máxima deseada (minutos)", 0.5, 30.0, float(actual["espera_objetivo_min"]), step=0.5,
            help="Por ejemplo, 3 minutos.",
        )
    costo_hora = st.number_input(
        "Costo de una hora de trabajo (opcional)", 0.0, 1_000_000.0, 0.0, step=10.0,
        help="En tu moneda, con cargas sociales. Por ejemplo 250. Si lo indicas, se estima cuánto ahorra el plan.",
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

with st.sidebar.expander("Prueba con semanas pasadas"):
    semanas_prueba = st.slider(
        "Cantidad de semanas", 4, 12, int(config_base.get("modelo", {}).get("semanas_prueba", 10)),
        help="Para medir qué tan bien pronostica, se esconden las últimas semanas, se pronostican como si "
        "fueran futuras y se comparan con lo que pasó. Más semanas: una medición más confiable, pero más lenta.",
    )

# --- Contenido principal -------------------------------------------------------

st.title("¿Cuántas personas necesitas en cada hora?")
st.markdown(
    "Sube las ventas de tu comercio y obtén **cuántos clientes van a llegar** la semana que viene, hora "
    "por hora, y **cuántas personas poner en cada turno**. Sin instalar nada."
)
if fuente in DEMOS:
    st.warning(
        f"**Estás viendo datos de ejemplo** de {DESCRIPCION_DEMO[DEMOS[fuente]]}. "
        "Sube tus ventas en **Subir mis ventas**, en la barra lateral (en el celular, el botón **»** arriba a la "
        "izquierda), para ver tu propio plan.",
        icon="👀",
    )
if agregado is None:
    paso1, paso2, paso3 = st.columns(3)
    paso1.markdown("**1 · Sube tus ventas**  \nCSV o Excel, tal como sale de la caja.")
    paso2.markdown("**2 · Ajusta**  \nCuántos clientes atiende una persona y cuánto margen quieres.")
    paso3.markdown("**3 · Descarga el plan**  \nExcel por día, listo para armar los turnos.")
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

config_modelo = {k: config[k] for k in ("calendario", "demanda", "modelo", "fechas_especiales")}
with st.spinner("Probando el pronóstico con semanas pasadas (puede tardar unos segundos)..."):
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
    help="El pronóstico se probó para la semana siguiente a los datos. Para semanas más adelante, "
    "las semanas del medio se completan con su propio pronóstico, y el error crece.",
)
fin_datos = serie["fecha_hora"].max()
if fin_datos >= semana_elegida and fuente not in DEMOS:
    st.caption(
        f"Tus datos llegan hasta el {fin_datos:%d/%m/%Y}, dentro de esta semana. Como en la prueba con "
        "semanas pasadas, el pronóstico usa solo lo registrado hasta el domingo anterior."
    )
with st.expander("📌 Eventos cerca del local (opcional)"):
    tabla_eventos = editor_de_eventos()
with st.spinner("Pronosticando la semana..."):
    resultado = pronostico.pronosticar_serie(artefacto, serie, config, semana_elegida)

# Ajuste por eventos: medido en el historial o manual (ver eventos.py).
ajustes_eventos = {}
if not tabla_eventos.empty:
    con_variables = tabla_con_variables(serie, yaml.safe_dump(config_modelo, allow_unicode=True))
    columnas_demanda = [c for c in ("demanda_p50", "demanda_p80", "p90") if c in resultado]
    partes = []
    for sucursal_evento, del_local_resultado in resultado.groupby("sucursal"):
        ajustes_eventos[sucursal_evento] = eventos.ajustes_de_la_semana(
            tabla_eventos, con_variables[con_variables["sucursal"] == sucursal_evento], semana_elegida
        )
        partes.append(eventos.aplicar(del_local_resultado, ajustes_eventos[sucursal_evento], columnas_demanda))
    resultado = pd.concat(partes, ignore_index=True)

resultado = dotacion.agregar_dotacion(resultado.rename(columns={"demanda_p50": "p50", "demanda_p80": "p80"}), config_dotacion)
resultado = resultado.rename(columns={"p50": "demanda_p50", "p80": "demanda_p80"})
tabla = reportes.tabla_dotacion(resultado)
backtest = artefacto["backtest"]

sucursales = sorted(serie["sucursal"].unique())
sucursal = st.selectbox("Sucursal", sucursales) if len(sucursales) > 1 else sucursales[0]
serie_local = serie[serie["sucursal"] == sucursal]
semana = pd.Timestamp(tabla["fecha"].min())
Nombre = nombre_demanda.capitalize()
nombre_plan = PLANES[cuantil].lower()


def miles(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def porcentaje(valor: float) -> str:
    return f"{valor:.0%}".replace("%", " %")


def como_leo(texto: str) -> None:
    with st.expander("¿Cómo leo esto?"):
        st.markdown(texto)


del_local = tabla[tabla["sucursal"] == sucursal]
horas_semana = int(del_local["personas_sugeridas"].sum())

# --- Resumen y tarjetas ----------------------------------------------------------
st.subheader(f"Tu plan para la semana del {semana:%d/%m/%Y}")
etiquetas = fechas_especiales.etiquetas_semana(semana, config)
etiquetas_con_eventos = {k: list(v) for k, v in etiquetas.items()}
if ajustes_eventos.get(sucursal) is not None:
    for _, evento in ajustes_eventos[sucursal].iterrows():
        etiquetas_con_eventos.setdefault(evento["fecha"], []).append(f"{eventos.TIPOS.get(evento['tipo'], '📌')} {evento['nombre']}")
decision_fechas = (artefacto.get("fechas_especiales") or {}).get(sucursal, {})
with st.container(border=True):
    st.markdown(" ".join(resumen.resumen_de_la_semana(del_local, nombre_demanda)))
    frase_fechas = resumen.frase_fechas_especiales(etiquetas, decision_fechas.get("usadas"))
    if frase_fechas:
        st.markdown(frase_fechas)
    ajustes_local = ajustes_eventos.get(sucursal)
    if ajustes_local is not None and not ajustes_local.empty:
        st.markdown("\n".join(f"- {eventos.frase(e, nombre_demanda, graficos.NOMBRES_DIA)}" for _, e in ajustes_local.iterrows()))

c1, c2, c3, c4 = st.container(key="tarjetas").columns(4)
c1.metric(
    "Horas de trabajo", miles(horas_semana),
    help=f"Suma de las personas sugeridas en cada hora de la semana, con el {nombre_plan}. "
    "Por ejemplo, 2 personas durante 3 horas son 6 horas de trabajo.",
)
backtest_local = None if backtest is None else backtest.query("sucursal == @sucursal")
frase_intercambio = None
if backtest_local is not None and not backtest_local.empty:
    elegido = getattr(artefacto["metodos"][sucursal], "nombre", "gradient_boosting")
    sugeridas_prueba = dotacion.calcular_personas(backtest_local[f"{elegido}_p{round(cuantil * 100)}"], config_dotacion)
    comparacion = dotacion.dotacion_fija_equivalente(backtest_local["real"], sugeridas_prueba, config_dotacion)
    semanas_eval = backtest_local["semana"].nunique()
    plan_h = comparacion["plan"]["horas_persona_sugeridas"] / semanas_eval
    fija_h = comparacion["fija"]["horas_persona_sugeridas"] / semanas_eval
    fijas = comparacion["personas_fijas"]
    corto_plan = comparacion["plan"]["porcentaje_horas_con_faltante"]
    corto_fija = comparacion["fija"]["porcentaje_horas_con_faltante"]
    c2.metric(
        f"Vs. {fijas} fijas", f"{(plan_h - fija_h) / fija_h:+.0%}".replace("%", " %").replace("-", "−"),
        help=f"Horas de trabajo del plan frente a poner {fijas} personas todo el día, medido en las "
        f"{semanas_eval} semanas pasadas de prueba: {miles(plan_h)} contra {miles(fija_h)} por semana. "
        f"{fijas} es la menor cantidad fija que queda corta en igual o menos horas que el plan.",
    )
    c3.metric(
        "Horas cortas de personal", porcentaje(corto_plan),
        delta=f"{fijas} fijas: {porcentaje(corto_fija)}", delta_color="off", delta_arrow="off",
        help="En las semanas pasadas de prueba, proporción de horas en que el plan dejó menos personas de "
        "las que hacían falta según los clientes que llegaron de verdad.",
    )
    if costo_hora > 0:
        diferencia = (fija_h - plan_h) * costo_hora
        c4.metric(
            "Ahorro semanal" if diferencia >= 0 else "Costo extra semanal", f"$ {miles(abs(diferencia))}",
            help=f"Diferencia de horas de trabajo por semana frente a {fijas} personas fijas, por el costo de una hora.",
        )
    else:
        c4.metric("Pico de personas", int(del_local["personas_sugeridas"].max()),
                  help="Lo máximo que hace falta a la vez en la semana. Indica el costo de una hora de trabajo "
                  "en la barra lateral para ver el ahorro en dinero.")
    frase_intercambio = resumen.frase_intercambio(plan_h, fija_h, corto_plan, corto_fija, fijas)
    st.markdown(f"⚖️ {frase_intercambio}")
    cortas_por_plan = {
        q: dotacion.costo_de_equivocarse(
            backtest_local["real"],
            dotacion.calcular_personas(backtest_local[f"{elegido}_p{round(q * 100)}"], config_dotacion),
            config_dotacion,
        )["porcentaje_horas_con_faltante"]
        for q in PLANES
    }
    if cortas_por_plan[cuantil] > cortas_por_plan[0.8]:
        st.warning(
            f"Con el {nombre_plan}, el {porcentaje(cortas_por_plan[cuantil])} de las horas quedaría corto de "
            f"personal; con el plan con margen, el {porcentaje(cortas_por_plan[0.8])}. Úsalo si prefieres ahorrar "
            "horas sabiendo que algunas van a quedar cortas.",
            icon="⚠️",
        )
else:
    c2.metric("Vs. personal fijo", "—", help="Hace falta más historia para probar el plan con semanas pasadas.")
    c3.metric("Horas cortas de personal", "—", help="Hace falta más historia para probar el plan con semanas pasadas.")
    c4.metric("Pico de personas", int(del_local["personas_sugeridas"].max()))

pestana_plan, pestana_demanda, pestana_productos, pestana_modelo, pestana_descargas = st.tabs(
    ["👥 Plan de personal", "📅 Cuándo llegan", "🛒 Qué se vende y cuándo", "🎯 ¿Qué tan bien pronostica?", "⬇️ Descargas"]
)

# Plan de personal -------------------------------------------------------------
with pestana_plan:
    como_leo(
        "- **La grilla** muestra cuántas personas conviene tener en cada hora de la semana. "
        "Cuanto más oscura la celda, más personas. Las celdas grises son horas en que el local está cerrado.\n"
        "- **Los turnos** agrupan esas horas: cada turno lleva las personas de su hora más cargada, así ninguna "
        "hora queda corta.\n"
        f"- Las personas se calculan con el **{nombre_plan}**. Puedes cambiarlo en la barra lateral."
    )
    st.markdown(f"**Personas sugeridas por hora · semana del {semana:%d/%m/%Y}**")
    st.dataframe(
        grilla_personas(del_local, etiquetas_con_eventos), width="stretch", height=7 * 35 + 38,
        column_config={"_index": st.column_config.Column(width="medium" if etiquetas_con_eventos else "small")},
    )
    st.caption("Cada celda es una hora: cuanto más oscura, más personas. Vacía: el local está cerrado. "
               "Los íconos marcan feriados, fechas comerciales y eventos (el detalle está en el resumen de arriba).")

    st.markdown("**Turnos sugeridos**")
    texto_cambios = st.text_input(
        "Hora en que empieza cada turno nuevo",
        value=", ".join(str(h) for h in reportes.cambios_de_turno_por_defecto(del_local)),
        help="Por ejemplo, 13 arma un turno de mañana y otro de tarde. 12, 16 arma tres turnos.",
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
        f"Con turnos, la semana lleva {miles(con_turnos)} horas de trabajo: "
        f"{porcentaje((con_turnos - por_hora) / por_hora) if por_hora else '0 %'} más que ajustar hora a hora "
        f"({miles(por_hora)}). Sumar refuerzos solo en las horas más cargadas acerca el costo al plan por hora."
    )

    st.markdown("**Resumen por día**")
    resumen_dia = reportes.resumen_por_dia(del_local)
    resumen_dia["fecha"] = pd.to_datetime(resumen_dia["fecha"]).dt.strftime("%d/%m")
    st.dataframe(
        resumen_dia[["dia", "fecha", "abre", "cierra", "demanda_total_p50", "demanda_total_p80", "horas_persona", "maximo_personas"]]
        .rename(columns={
            "dia": "Día", "fecha": "Fecha", "abre": "Abre", "cierra": "Cierra",
            "demanda_total_p50": f"{Nombre} esperados", "demanda_total_p80": f"{Nombre} con margen",
            "horas_persona": "Horas de trabajo", "maximo_personas": "Máximo de personas",
        })
        .style.format({f"{Nombre} esperados": "{:.0f}", f"{Nombre} con margen": "{:.0f}"}),
        hide_index=True,
        width="stretch",
    )

    fechas = list(del_local["fecha"].unique())
    dia = st.selectbox(
        "Ver un día hora por hora",
        fechas,
        format_func=lambda f: f"{graficos.NOMBRES_DIA[pd.Timestamp(f).day_of_week]} {pd.Timestamp(f):%d/%m}",
    )
    st.pyplot(
        graficos.dotacion_dia(
            del_local[del_local["fecha"] == dia],
            titulo=f"De los {nombre_demanda} a las personas · {graficos.NOMBRES_DIA[pd.Timestamp(dia).day_of_week]} {pd.Timestamp(dia):%d/%m/%Y}",
            nombre=nombre_demanda,
            cuantil=f"el {nombre_plan}",
        ),
        width="stretch",
    )

    if backtest_local is not None and not backtest_local.empty:
        st.markdown("**¿Cuánto cuesta equivocarse?**")
        st.caption(
            f"En las semanas pasadas de prueba: cada plan frente a las personas que hacían falta según los "
            f"{nombre_demanda} que llegaron de verdad."
        )
        n = len(backtest_local)
        tipica = int(np.median(dotacion.calcular_personas(backtest_local[f"{elegido}_p80"], config_dotacion)))
        planes = {
            f"{max(tipica - 1, 1)} personas fijas": np.full(n, max(tipica - 1, 1)),
            f"{tipica} personas fijas": np.full(n, tipica),
            **{
                nombre: dotacion.calcular_personas(backtest_local[f"{elegido}_p{round(q * 100)}"], config_dotacion)
                for q, nombre in PLANES.items()
            },
        }
        costos = pd.DataFrame(
            {nombre: dotacion.costo_de_equivocarse(backtest_local["real"], s, config_dotacion) for nombre, s in planes.items()}
        ).T
        costos.index.name = "Plan"
        st.dataframe(
            costos[["horas_persona_sugeridas", "horas_persona_de_mas", "horas_con_faltante", "porcentaje_horas_con_faltante"]]
            .rename(columns={
                "horas_persona_sugeridas": "Horas de trabajo", "horas_persona_de_mas": "Horas de más",
                "horas_con_faltante": "Horas cortas", "porcentaje_horas_con_faltante": "% de horas cortas",
            })
            .style.format({
                "Horas de trabajo": "{:,.0f}", "Horas de más": "{:,.0f}",
                "Horas cortas": "{:,.0f}", "% de horas cortas": "{:.1%}",
            }),
            width="stretch",
        )

# Cuándo llegan ------------------------------------------------------------------
with pestana_demanda:
    como_leo(
        f"- **El mapa de calor** muestra cuántos {nombre_demanda} llegan en promedio en cada hora de cada día. "
        "Las celdas más oscuras son las horas más cargadas.\n"
        "- **El horario** se detectó solo, con las horas en que hubo ventas en al menos la mitad de las semanas.\n"
        f"- **El gráfico de abajo** muestra el total de {nombre_demanda} por semana, para ver temporadas."
    )
    abiertas = serie_local[serie_local["abierto"]]
    d1, d2, d3 = st.columns(3)
    d1.metric("Semanas de historia", (serie_local["fecha_hora"].max() - serie_local["fecha_hora"].min()).days // 7,
              help=f"Del {serie_local['fecha_hora'].min():%d/%m/%Y} al {serie_local['fecha_hora'].max():%d/%m/%Y}")
    d2.metric(f"{Nombre} en total", miles(serie_local["tickets"].sum()))
    d3.metric(f"{Nombre} por hora abierta", f"{abiertas['tickets'].mean():.1f}".replace(".", ","))
    st.pyplot(graficos.mapa_calor(serie_local, nombre=nombre_demanda), width="stretch")
    izquierda, derecha = st.columns([1, 2])
    with izquierda:
        st.markdown("**Horario detectado**")
        st.dataframe(tabla_horario(horarios[sucursal]), hide_index=True, width="stretch")
    with derecha:
        cerrados = sorted(serie_local.loc[serie_local["en_horario"] & serie_local["cerrado"], "fecha"].dt.date.unique())
        st.markdown("**Días que normalmente abre, pero sin ventas** (se tratan como cerrados)")
        st.write(", ".join(f"{d:%d/%m/%Y}" for d in cerrados) or "Ninguno.")
    st.pyplot(graficos.demanda_semanal(serie_local, nombre=nombre_demanda), width="stretch")

# ¿Qué tan bien pronostica? -----------------------------------------------------
with pestana_modelo:
    metodo_elegido = getattr(artefacto["metodos"][sucursal], "nombre", "")
    if backtest_local is None or backtest_local.empty:
        st.warning(
            "Todavía no hay historia suficiente para probar el pronóstico con semanas pasadas. Mientras tanto "
            "se usa el promedio de las últimas 4 semanas, que es lo más seguro con pocos datos."
        )
    else:
        metricas = artefacto["metricas"][sucursal]
        error = metricas.loc[metodo_elegido, "WAPE"]
        error_simple = metricas.loc["naive_estacional", "WAPE"]
        cobertura = metricas.loc[metodo_elegido, "cobertura_P80"]
        como_leo(
            f"- Se escondieron las últimas **{semanas_prueba} semanas**, se pronosticaron como si fueran futuras "
            "y se compararon con lo que pasó.\n"
            f"- **Cuánto se equivoca (en %)**: de cada 100 {nombre_demanda}, en cuántos se erró, sumando los de más "
            "y los de menos. Cuanto más bajo, mejor.\n"
            "- **Cobertura del plan con margen**: en qué parte de las horas alcanzó el plan con margen. "
            "Lo esperado es cerca del 80 %.\n"
            "- Se usa automáticamente el método que menos se equivocó."
        )
        st.markdown(
            f"En las últimas {semanas_prueba} semanas, el pronóstico se equivocó en un **{porcentaje(error)}** "
            f"de los {nombre_demanda}. Repetir la semana anterior se equivocaba en un {porcentaje(error_simple)}. "
            f"El plan con margen alcanzó en el **{porcentaje(cobertura)}** de las horas (lo esperado: cerca del 80 %; "
            "las primeras semanas de prueba no tienen corrección, porque no hay semanas anteriores con qué hacerla)."
        )
        tabla_metricas = metricas.rename(index=NOMBRES_METODO, columns={
            "MAE": f"Error promedio ({nombre_demanda} por hora)",
            "WAPE": "Cuánto se equivoca (en %)",
            "cobertura_P80": "Cobertura del plan con margen",
            "cobertura_P90": "Cobertura del plan prudente",
        })
        tabla_metricas.index.name = "Método"
        tabla_metricas.insert(0, "Elegido", ["✓" if m == metodo_elegido else "" for m in metricas.index])
        st.dataframe(
            tabla_metricas.style.format({
                f"Error promedio ({nombre_demanda} por hora)": "{:.1f}",
                "Cuánto se equivoca (en %)": "{:.0%}",
                "Cobertura del plan con margen": "{:.0%}",
                "Cobertura del plan prudente": "{:.0%}",
            }),
            width="stretch",
        )

        calibracion_local = artefacto.get("calibracion")
        if calibracion_local is not None:
            calibracion_local = calibracion_local.query("sucursal == @sucursal and metodo == @metodo_elegido")
        if calibracion_local is not None and not calibracion_local.empty:
            st.markdown("**Corrección del margen**")
            st.caption(
                "Los planes con margen y prudente se corrigen con los errores de las semanas anteriores, para que "
                "alcancen en la proporción de horas que prometen. Para medirlo sin hacer trampa, cada semana se "
                f"corrigió solo con las anteriores ({int(calibracion_local['semanas_medidas'].iloc[0])} semanas medidas)."
            )
            st.dataframe(
                pd.DataFrame({
                    "Plan": [PLANES[q] for q in calibracion_local["cuantil"]],
                    "Promete alcanzar en": [porcentaje(q) for q in calibracion_local["cuantil"]],
                    "Sin corregir": [porcentaje(v) for v in calibracion_local["cobertura_antes"]],
                    "Corregido": [porcentaje(v) for v in calibracion_local["cobertura_despues"]],
                }),
                hide_index=True,
                width="stretch",
            )
        if "error_sin" in decision_fechas:
            st.markdown("**Feriados y fechas comerciales**")
            st.caption(
                f"Se probó el modelo con y sin estas fechas en las mismas semanas. Sin ellas se equivocó en un "
                f"{decision_fechas['error_sin']:.1%} y con ellas en un {decision_fechas['error_con']:.1%}. "
                .replace("%", " %").replace(".", ",", 2)
                + ("Como mejoran el pronóstico, se usan." if decision_fechas["usadas"] else
                   "Como no lo mejoran de forma clara (hace falta al menos 0,2 puntos menos), no se usan: así el "
                   "modelo no aprende algo que fue casualidad. Igual se marcan en el plan.")
            )
        semanas = sorted(backtest_local["semana"].unique())
        mediana = evaluacion.semana_mediana(backtest_local, metodo_elegido)
        semana_grafico = st.select_slider(
            "Semana pasada para comparar", options=semanas, value=mediana,
            format_func=lambda s: f"{pd.Timestamp(s):%d/%m/%Y}",
            help="Empieza en una semana con un error típico, ni la mejor ni la peor.",
        )
        grafico = backtest_local[backtest_local["semana"] == semana_grafico].rename(
            columns={f"{metodo_elegido}_p50": "p50", f"{metodo_elegido}_p80": "p80"}
        )
        fin = pd.Timestamp(semana_grafico) + pd.Timedelta(days=6)
        st.pyplot(
            graficos.real_vs_pronostico(
                grafico, nombre=nombre_demanda,
                titulo=f"Lo que pasó frente al pronóstico · semana del {pd.Timestamp(semana_grafico):%d/%m} al {fin:%d/%m/%Y}",
            ),
            width="stretch",
        )
        with st.expander("Detalles técnicos"):
            st.markdown(
                "- **Prueba con semanas pasadas** (*backtesting* con origen móvil): cada semana de prueba se "
                "pronosticó entera con los datos hasta el domingo anterior, sin mirar el futuro.\n"
                "- **Cuánto se equivoca (en %)** es el WAPE: la suma de los errores absolutos dividida por la "
                "demanda total. El error promedio por hora es el MAE.\n"
                "- **Plan ajustado, con margen y prudente** son los cuantiles P50, P80 y P90 del pronóstico: el "
                "P80 es una cantidad que, en teoría, no se supera en 8 de cada 10 horas. La cobertura mide cuántas "
                "veces se cumplió.\n"
                "- **Corrección del margen**: ajuste conformal de los cuantiles superiores con los residuos de las "
                "semanas de prueba anteriores, escalado con la raíz del P50 (ver `calibracion.py`).\n"
                "- **Métodos comparados**: repetir la misma hora de la semana anterior, el promedio de las "
                "últimas 4 semanas, y un modelo de *gradient boosting* con pérdida por cuantiles "
                "(`HistGradientBoostingRegressor` de scikit-learn) con variables de calendario y de semanas "
                "anteriores. Se elige el de menor WAPE."
            )

# Qué se vende y cuándo ------------------------------------------------------------
def tabla_calor(tabla: pd.DataFrame, decimales: int = 0, sufijo: str = ""):
    """Tabla coloreada con la rampa naranja (más oscuro = más venta), con coma decimal."""
    mapa = LinearSegmentedColormap.from_list("naranjas", graficos.RAMPA_NARANJA)
    return tabla.style.background_gradient(cmap=mapa, axis=None, text_color_threshold=0.45).format(
        lambda v: f"{v:,.{decimales}f}".replace(",", " ").replace(".", ",").replace(" ", ".") + sufijo
    )


def excel_productos(hojas: dict[str, pd.DataFrame]) -> bytes:
    salida = io.BytesIO()
    with pd.ExcelWriter(salida, engine="openpyxl") as excel:
        for nombre, tabla in hojas.items():
            tabla.to_excel(excel, sheet_name=nombre[:31], index=False)
            for columna in excel.sheets[nombre[:31]].columns:
                ancho = max(len(str(c.value or "")) for c in columna)
                excel.sheets[nombre[:31]].column_dimensions[columna[0].column_letter].width = min(max(ancho + 2, 10), 50)
    return salida.getvalue()


def mostrar_productos(ventas: pd.DataFrame, clave: str) -> None:
    como_leo(
        "- Arriba eliges el período, los días, la franja y el lugar: todo lo de la pestaña usa ese filtro.\n"
        "- Las **familias** agrupan productos parecidos. Si tus datos no las traen, se arman por palabras de la "
        "descripción y las puedes corregir en **Familias de productos**.\n"
        "- En los mapas de calor, cada celda es el **promedio por semana** de ese día y hora: más oscuro, más venta.\n"
        "- **Suben y bajan** compara las últimas 4 semanas con las 4 anteriores."
    )
    with st.expander("Familias de productos (puedes corregirlas)"):
        st.caption(
            "Cada producto va en una familia. Si tus datos no la traen, se propone una por palabras de la descripción "
            "(es un punto de partida: revísala). También puedes subir una tabla con las columnas producto y familia."
        )
        subida = st.file_uploader("Subir tabla producto → familia (CSV)", type=["csv"], key="familias_csv")
        familias = productos.tabla_familias(ventas)
        if subida is not None:
            propia = pd.read_csv(subida, sep=None, engine="python")
            propia.columns = [str(c).strip().lower() for c in propia.columns]
            if {"producto", "familia"} <= set(propia.columns):
                mapa = propia.drop_duplicates("producto").set_index(propia["producto"].astype(str))["familia"]
                familias["familia"] = familias["producto"].map(mapa).fillna(familias["familia"])
            else:
                st.error("La tabla necesita las columnas producto y familia.")
        familias = st.data_editor(
            familias, hide_index=True, width="stretch", height=260, disabled=["producto", "unidades"],
            key=f"familias_{clave}_{subida.file_id if subida is not None else ''}",
            column_config={
                "producto": "Producto", "unidades": st.column_config.NumberColumn("Unidades", format="%d"),
                "familia": st.column_config.TextColumn("Familia", help="Escribe la familia, por ejemplo Bebidas."),
            },
        )
        st.download_button(
            "Descargar tabla de familias (CSV)", familias[["producto", "familia"]].to_csv(index=False).encode("utf-8"),
            "familias.csv", "text/csv",
        )
    ventas = productos.con_familias(ventas, familias)

    # Filtros.
    inicio, fin = ventas["fecha"].min().date(), ventas["fecha"].max().date()
    f1, f2 = st.columns(2)
    rango = f1.date_input("Período", (inicio, fin), min_value=inicio, max_value=fin, format="DD/MM/YYYY")
    desde, hasta = (rango if isinstance(rango, tuple) and len(rango) == 2 else (inicio, fin))
    dias = f2.multiselect(
        "Días de la semana", list(range(7)), format_func=lambda d: graficos.NOMBRES_DIA[d],
        placeholder="Todos", help="Déjalo vacío para ver todos los días.",
    )
    f3, f4 = st.columns(2)
    hora_min, hora_max = int(ventas["hora"].min()), int(ventas["hora"].max()) + 1
    horas = f3.slider("Franja horaria", hora_min, hora_max, (hora_min, hora_max), format="%d h")
    lugares = None
    if "lugar" in ventas and ventas["lugar"].nunique() > 1:
        lugares = f4.multiselect("Lugar", sorted(ventas["lugar"].unique()), placeholder="Todos")
    medida = "cantidad"
    if "importe" in ventas and ventas["importe"].notna().any():
        medida = f4.radio("Medir en", ["cantidad", "importe"], horizontal=True,
                          format_func=lambda m: "Unidades" if m == "cantidad" else "Importe")
    nombre_medida = "Unidades" if medida == "cantidad" else "Importe"
    filtradas = productos.filtrar(ventas, desde, hasta, dias, horas, lugares)
    if filtradas.empty:
        st.warning("No hay ventas con estos filtros.")
        return

    with st.container(border=True):
        st.markdown(" ".join(productos.resumen(filtradas, medida)) or "Hay pocas ventas para resumir.")

    # Ranking.
    st.markdown(f"**Lo que más se vende** · {nombre_medida.lower()} del período")
    r1, r2 = st.columns(2)
    ranking_familias = productos.ranking(filtradas, "familia", medida, 10)
    ranking_productos = productos.ranking(filtradas, "producto", medida, 10)
    r1.altair_chart(barras(ranking_familias, "familia", "total", f"{nombre_medida} por familia"), width="stretch")
    r2.altair_chart(barras(ranking_productos, "producto", "total", f"{nombre_medida} por producto"), width="stretch")

    # Cuándo se vende.
    st.markdown("**Cuándo se vende cada cosa**")
    c1, c2 = st.columns([1, 2])
    por = c1.radio("Ver por", ["familia", "producto"], horizontal=True, format_func=str.capitalize, key=f"cuando_por_{clave}")
    opciones = productos.ranking(filtradas, por, medida, 50)[por].tolist()
    elegido = c2.selectbox(por.capitalize(), opciones, key=f"cuando_cual_{clave}")
    del_elegido = filtradas[filtradas[por] == elegido]
    franja = productos.franja_principal(del_elegido)
    if franja:
        st.caption(f"«{elegido}» se vende sobre todo de {franja[0]} a {franja[1]} h.")
    mapa = productos.mapa_dia_hora(del_elegido, medida)
    mapa.index = [graficos.NOMBRES_DIA[d][:3] for d in mapa.index]
    mapa.columns = [f"{h} h" for h in mapa.columns]
    st.dataframe(tabla_calor(mapa, 1), width="stretch")

    # Momento del año.
    st.markdown("**Momento del año**")
    principales = ranking_familias["familia"].head(5).tolist()
    semanal = productos.evolucion(filtradas, "familia", medida, grupos=principales)
    semanal = semanal.reset_index().melt(id_vars="fecha", var_name="Familia", value_name=nombre_medida)
    st.altair_chart(
        alt.Chart(semanal).mark_line(strokeWidth=2).encode(
            x=alt.X("fecha:T", title="Semana", axis=alt.Axis(format="%d/%m/%y")),
            y=alt.Y(f"{nombre_medida}:Q", title=f"{nombre_medida} por semana"),
            color=alt.Color("Familia:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Familia", alt.Tooltip("fecha:T", title="Semana", format="%d/%m/%Y"), nombre_medida],
        ).properties(height=280),
        width="stretch",
    )
    meses = productos.estacionalidad(filtradas[filtradas["familia"].isin(principales)], "familia", medida)
    if meses.shape[1] >= 3:
        nombres_mes = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
        meses.columns = [nombres_mes[m - 1] for m in meses.columns]
        st.caption("Cada mes frente al mes promedio de la familia: 1,20 es un 20 % más; 0,80, un 20 % menos.")
        meses.index.name = "Familia"
        st.dataframe(tabla_calor(meses, 2), width="stretch")
    pais = config["calendario"].get("pais_feriados")
    especiales = productos.en_fechas_especiales(filtradas, pais, config["calendario"].get("subdivision_feriados"),
                                                "familia", medida)
    if not especiales.empty and especiales.shape[1] > 0:
        st.caption("En fechas especiales: cuánto cambia la venta diaria frente a un día normal. Con pocos días, tómalo con cautela.")
        especiales.index.name = "Familia"
        st.dataframe(
            especiales.loc[[f for f in principales if f in especiales.index]].style.format(
                lambda v: "" if pd.isna(v) else f"{v:+.0%}".replace("%", " %")
            ),
            width="stretch",
        )

    # Comparación entre lugares.
    if "lugar" in filtradas and filtradas["lugar"].nunique() > 1:
        st.markdown("**Comparación entre lugares** · parte de cada familia en la venta de cada lugar")
        comparacion = productos.por_lugar(filtradas, "familia", medida)
        comparacion.index.name = "Lugar"
        st.dataframe(tabla_calor(comparacion[[f for f in principales if f in comparacion]] * 100, 0, " %"), width="stretch")

    # Suben y bajan.
    suben, bajan = productos.suben_y_bajan(filtradas, "producto", medida)
    st.markdown("**Productos que suben y bajan** · últimas 4 semanas contra las 4 anteriores")
    s1, s2 = st.columns(2)
    for columna, tabla_cambio, titulo in ((s1, suben, "📈 Suben"), (s2, bajan, "📉 Bajan")):
        columna.markdown(titulo)
        if tabla_cambio.empty:
            columna.caption("Ninguno con un cambio claro.")
            continue
        columna.dataframe(
            tabla_cambio.assign(cambio=tabla_cambio["cambio"].map(
                lambda v: "nuevo" if pd.isna(v) else f"{v:+.0%}".replace("%", " %")
            ))[["producto", "anterior", "actual", "cambio"]].rename(columns={
                "producto": "Producto", "anterior": "Antes", "actual": "Ahora", "cambio": "Cambio"}),
            hide_index=True, width="stretch",
        )

    # Se compran juntos.
    juntos = productos.pares(filtradas)
    if not juntos.empty:
        st.markdown("**Se compran juntos** · pares más frecuentes en un mismo ticket")
        st.dataframe(
            juntos.assign(de_los_tickets_con_a=juntos["de_los_tickets_con_a"].map(lambda v: f"{v:.0%}".replace("%", " %")))
            .rename(columns={"producto_a": "Si compran", "producto_b": "también llevan", "tickets": "Tickets",
                             "de_los_tickets_con_a": "De los tickets con el primero"}),
            hide_index=True, width="stretch",
        )

    # Pronóstico por familia.
    st.markdown("**Unidades por familia para la semana siguiente**")
    futuro = productos.pronostico_familias(ventas)
    if futuro.get("usar"):
        st.caption(
            f"Promedio del mismo día en las últimas 4 semanas. En {futuro['semanas_prueba']} semanas pasadas se "
            f"equivocó en un {futuro['error_promedio']:.0%}, contra un {futuro['error_baseline']:.0%} de repetir la "
            "semana anterior: por eso se muestra. Sirve para reponer o preparar mercadería.".replace("%", " %")
        )
        tabla_futuro = futuro["pronostico"][[f for f in principales if f in futuro["pronostico"]]].T
        tabla_futuro.columns = [f"{graficos.NOMBRES_DIA[d.day_of_week][:3]} {d:%d/%m}" for d in tabla_futuro.columns]
        tabla_futuro.index.name = "Familia"
        st.dataframe(tabla_futuro.astype(int), width="stretch")
    elif "error_promedio" in futuro:
        st.caption(
            "No se muestra: en las semanas pasadas no le ganó a repetir la semana anterior "
            f"({futuro['error_promedio']:.0%} contra {futuro['error_baseline']:.0%} de error).".replace("%", " %")
        )
    else:
        st.caption(f"No se muestra: {futuro['motivo']}.")

    st.download_button(
        "Descargar rankings (Excel)",
        excel_productos({
            "Familias": ranking_familias.rename(columns={"familia": "Familia", "total": nombre_medida, "parte": "Parte"}),
            "Productos": productos.ranking(filtradas, "producto", medida, 200).rename(
                columns={"producto": "Producto", "total": nombre_medida, "parte": "Parte"}),
            "Suben": suben, "Bajan": bajan,
            **({"Se compran juntos": juntos} if not juntos.empty else {}),
        }),
        "que_se_vende.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


with pestana_productos:
    if fuente in DEMOS:
        archivo_demo, columnas_demo, formato_demo = DEMO_PRODUCTOS[DEMOS[fuente]]
        datos_productos = ventas_por_producto(DEMOS[fuente], None, archivo_demo, columnas_demo, formato_demo)
        clave_productos = DEMOS[fuente]
    elif columnas_producto:
        try:
            datos_productos = ventas_por_producto(clave_datos, contenido, archivo.name, columnas_producto, formato_fecha)
        except Exception as error:  # el mensaje se muestra a quien subió el archivo
            st.error(f"No se pudieron leer los productos: {error}")
            datos_productos = None
        clave_productos = str(hash(contenido))
    else:
        datos_productos = None
    if datos_productos is None or datos_productos.empty:
        st.info(
            "Para ver qué se vende y cuándo, tu archivo necesita una fila por producto vendido. Elige la columna del "
            "producto en **Columnas de producto (opcional)**, en la barra lateral."
        )
    else:
        mostrar_productos(datos_productos, clave_productos)

# Descargas ----------------------------------------------------------------------
with pestana_descargas:
    st.markdown(
        "**Para la cartelera:** el Excel se abre listo para imprimir. La primera hoja es la grilla de la semana con "
        "colores según la carga; después vienen el resumen, los turnos y una hoja por día con cada hora."
    )
    notas_excel = [frase_fechas] if frase_fechas else []
    if ajustes_eventos.get(sucursal) is not None:
        notas_excel += [eventos.frase(e, nombre_demanda, graficos.NOMBRES_DIA).replace("**", "")
                        for _, e in ajustes_eventos[sucursal].iterrows()]
    st.download_button(
        "Descargar Excel para imprimir",
        excel_en_memoria(
            resultado, f"Dotación sugerida · semana del {semana:%d/%m/%Y}", cambios, cuantil,
            nombre_demanda, etiquetas_con_eventos, notas_excel,
        ),
        "dotacion_semanal.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )
    st.markdown(
        "**Para otro sistema:** el CSV tiene una fila por hora abierta, con columnas fijas "
        "(`sucursal, fecha, hora, demanda_p50, demanda_p80, personas_sugeridas, metodo`), "
        "pensado para cargarlo en un planificador de turnos."
    )
    st.download_button(
        "Descargar CSV", tabla.to_csv(index=False).encode("utf-8"), "dotacion_sugerida.csv", "text/csv"
    )
    st.markdown(
        "**Para repetirlo cada semana:** la configuración guarda lo que elegiste aquí (columnas, calendario, "
        "personal y turnos) para correrlo con la línea de comandos sin volver a elegir nada."
    )
    st.download_button(
        "Descargar configuración", configuracion_para_descargar(cambios).encode("utf-8"),
        "mi_comercio.yaml", "text/yaml",
    )
    vista_tabla = tabla.assign(metodo=tabla["metodo"].map(NOMBRES_METODO).fillna(tabla["metodo"]))
    st.dataframe(
        vista_tabla.rename(columns={
            "sucursal": "Sucursal", "fecha": "Fecha", "hora": "Hora",
            "demanda_p50": f"{Nombre} esperados", "demanda_p80": f"{Nombre} con margen",
            "personas_sugeridas": "Personas", "metodo": "Método", "evento": "Evento",
        }),
        hide_index=True,
        width="stretch",
    )

plt.close("all")
st.caption(
    "Los clientes que atiende una persona son un supuesto: en un comercio real conviene medirlo. "
    "Datos de los ejemplos: Online Retail II (UCI, CC BY 4.0) y The Bread Basket (OpenML, CC0). "
    "[Código y metodología en GitHub](https://github.com/Jonathanrr98/forecast-demanda-retail)."
)
