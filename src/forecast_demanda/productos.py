"""Análisis de ventas por producto y familia: qué se vende y cuándo.

Formato estándar (una fila por producto vendido en un ticket):
- fecha_hora: momento de la venta.
- producto: nombre legible (la descripción si existe, si no el código).
- familia: grupo de productos (de los datos, de una tabla o por palabras clave).
- cantidad: unidades (1 si el archivo no la trae).
- importe: dinero de la línea (opcional).
- ticket: número de ticket (opcional, para los pares que se compran juntos).
- lugar: sucursal, local o país (opcional).
"""

import re
from itertools import combinations

import numpy as np
import pandas as pd

from forecast_demanda import fechas_especiales
from forecast_demanda.calendario import feriados
from forecast_demanda.adaptadores.csv_generico import _texto_fecha_hora, leer_fechas
from forecast_demanda.graficos import NOMBRES_DIA

SIN_FAMILIA = "Otros"

# Agrupación inicial por palabras de la descripción (en español e inglés).
# Se busca en orden: la primera familia que coincide gana. Es un punto de
# partida que el usuario corrige en la app.
PALABRAS_FAMILIA = {
    "Navidad": ["navidad", "navideño", "navideña", "christmas", "xmas", "advent"],
    # Primero los objetos: "bread bin" es un recipiente, no pan.
    "Bolsas": ["bag", "bolsa", "tote"],
    "Velas y luces": ["candle", "vela", "t-light", "lantern", "light", "luz", "lamp"],
    "Cocina y vajilla": ["mug", "taza", "cup", "teacup", "saucer", "teapot", "plate", "plato", "bowl", "jar",
                         "frasco", "bottle", "botella", "jug", "jarra", "tray", "bandeja", "bin", "lunch box",
                         "tin", "baking", "case", "stand", "spoon", "cuchara", "cutlery", "napkin", "servilleta"],
    "Papelería": ["card", "tarjeta", "wrap", "paper", "papel", "notebook", "cuaderno", "pen", "lápiz", "sticker"],
    "Decoración": ["heart", "sign", "decoration", "frame", "marco", "clock", "reloj", "cushion", "doormat",
                   "hanging", "ornament", "wall", "garland", "bunting", "flower", "flor"],
    "Fiesta y juegos": ["party", "fiesta", "toy", "juguete", "game", "juego", "balloon", "globo", "doll"],
    "Bebidas": ["café", "cafe", "coffee", "té", "tea", "chocolate caliente", "hot chocolate", "jugo", "juice",
                "agua", "water", "refresco", "gaseosa", "coke", "soda", "smoothie", "cerveza", "beer", "vino",
                "wine", "latte", "cappuccino", "espresso", "mate"],
    "Panes": ["pan", "bread", "baguette", "flauta", "tostada", "toast", "focaccia", "farm house"],
    "Dulces y pastelería": ["medialuna", "croissant", "pastry", "factura", "torta", "cake", "alfajor", "galleta",
                            "cookie", "biscuit", "bizcocho", "budín", "muffin", "scone", "brownie", "tarta",
                            "tartine", "bakewell", "jammie", "tiffin", "dulce", "fudge", "caramel", "postre"],
    "Comidas": ["sándwich", "sandwich", "ensalada", "salad", "sopa", "soup", "empanada", "pizza", "milanesa",
                "frittata", "brunch", "chicken", "pollo", "egg", "huevo", "tostado"],
    "Lácteos": ["leche", "milk", "yogur", "yogurt", "queso", "cheese", "manteca", "butter"],
    "Limpieza": ["limpieza", "detergente", "jabón", "soap", "lavandina", "cleaning"],
}


def familia_por_palabras(nombre: str) -> str:
    texto = f" {str(nombre).lower()} "
    for familia, palabras in PALABRAS_FAMILIA.items():
        for palabra in palabras:
            # La palabra entera, con plural opcional: "bag" encuentra "bags" pero no "teacup" a "tea".
            if re.search(rf"(?<![a-záéíóúñ]){re.escape(palabra)}(?:s|es)?(?![a-záéíóúñ])", texto):
                return familia
    return SIN_FAMILIA


def tabla_familias(ventas: pd.DataFrame) -> pd.DataFrame:
    """Producto → familia inicial: la de los datos si existe, si no por palabras clave."""
    productos = ventas.groupby("producto", observed=True)["cantidad"].sum().sort_values(ascending=False)
    tabla = pd.DataFrame({"producto": productos.index.astype(str), "unidades": productos.to_numpy()})
    if "familia_original" in ventas and ventas["familia_original"].notna().any():
        original = ventas.dropna(subset=["familia_original"]).groupby("producto", observed=True)["familia_original"].first()
        tabla["familia"] = tabla["producto"].map(original.astype(str)).fillna(SIN_FAMILIA)
    else:
        tabla["familia"] = [familia_por_palabras(p) for p in tabla["producto"]]
    return tabla


def preparar(crudo: pd.DataFrame, columnas: dict, formato_fecha: str | None = None) -> pd.DataFrame:
    """Convierte un archivo de ventas al formato estándar de este módulo.

    `columnas` indica la fecha y hora (como en el adaptador genérico) y las
    columnas de producto: producto, descripcion, familia, cantidad, importe o
    precio, ticket_id y lugar. Solo hace falta una de producto o descripcion.
    """
    ventas = pd.DataFrame(index=crudo.index)
    ventas["fecha_hora"] = leer_fechas(_texto_fecha_hora(crudo, columnas), formato_fecha)
    nombre = columnas.get("descripcion") or columnas.get("producto")
    if not nombre:
        raise ValueError("Elige la columna del producto o de su descripción.")
    ventas["producto"] = crudo[nombre].astype(str).str.strip()
    if columnas.get("cantidad"):
        ventas["cantidad"] = pd.to_numeric(crudo[columnas["cantidad"]], errors="coerce")
    else:
        ventas["cantidad"] = 1.0
    if columnas.get("importe"):
        ventas["importe"] = pd.to_numeric(crudo[columnas["importe"]], errors="coerce")
    elif columnas.get("precio"):
        ventas["importe"] = pd.to_numeric(crudo[columnas["precio"]], errors="coerce") * ventas["cantidad"]
    for clave, columna in (("ticket_id", "ticket"), ("lugar", "lugar"), ("familia", "familia_original")):
        if columnas.get(clave):
            ventas[columna] = crudo[columnas[clave]].astype(str).str.strip()
    # Devoluciones, ajustes y filas sin fecha no son ventas.
    ventas = ventas[ventas["fecha_hora"].notna() & (ventas["cantidad"] > 0) & (ventas["producto"] != "")]
    return ventas.reset_index(drop=True)


def con_familias(ventas: pd.DataFrame, familias: pd.DataFrame) -> pd.DataFrame:
    """Agrega la columna familia según la tabla producto → familia (editable)."""
    mapa = familias.dropna(subset=["producto"]).drop_duplicates("producto").set_index("producto")["familia"]
    salida = ventas.copy()
    salida["familia"] = salida["producto"].astype(str).map(mapa).fillna(SIN_FAMILIA).replace("", SIN_FAMILIA)
    salida["fecha"] = salida["fecha_hora"].dt.normalize()
    salida["hora"] = salida["fecha_hora"].dt.hour
    salida["dia_semana"] = salida["fecha_hora"].dt.day_of_week
    return salida


def filtrar(ventas: pd.DataFrame, desde=None, hasta=None, dias=None, horas=None, lugares=None) -> pd.DataFrame:
    """Filtra por rango de fechas (inclusive), días de la semana (0 = lunes), franja y lugar."""
    marca = pd.Series(True, index=ventas.index)
    if desde is not None:
        marca &= ventas["fecha"] >= pd.Timestamp(desde)
    if hasta is not None:
        marca &= ventas["fecha"] <= pd.Timestamp(hasta)
    if dias:
        marca &= ventas["dia_semana"].isin(dias)
    if horas is not None:
        marca &= ventas["hora"].between(horas[0], horas[1] - 1)
    if lugares and "lugar" in ventas:
        marca &= ventas["lugar"].isin(lugares)
    return ventas[marca]


def ranking(ventas: pd.DataFrame, por: str = "producto", medida: str = "cantidad", n: int = 10) -> pd.DataFrame:
    """Los `n` productos o familias que más venden, con su parte del total."""
    totales = ventas.groupby(por, observed=True)[medida].sum().sort_values(ascending=False)
    tabla = totales.head(n).rename("total").reset_index()
    tabla["parte"] = tabla["total"] / totales.sum() if totales.sum() else 0.0
    return tabla


def mapa_dia_hora(ventas: pd.DataFrame, medida: str = "cantidad") -> pd.DataFrame:
    """Promedio por semana de cada día y hora (filas: día de la semana, columnas: hora)."""
    semanas = max(ventas["fecha"].nunique() / 7, 1)
    tabla = ventas.groupby(["dia_semana", "hora"])[medida].sum().unstack(fill_value=0) / semanas
    tabla = tabla.reindex(index=range(7), fill_value=0)
    # Se quitan las horas de los extremos casi sin ventas (por ejemplo una venta suelta a la 1 h).
    activas = tabla.columns[tabla.max() >= 0.02 * tabla.to_numpy().max()]
    if len(activas):
        tabla = tabla.loc[:, activas.min():activas.max()]
    return tabla


def franja_principal(ventas: pd.DataFrame, largo: int = 3) -> tuple[int, int] | None:
    """El tramo de `largo` horas seguidas en que más se vende: (desde, hasta)."""
    por_hora = ventas.groupby("hora")["cantidad"].sum()
    if por_hora.empty:
        return None
    horas = range(int(por_hora.index.min()), int(por_hora.index.max()) + 1)
    por_hora = por_hora.reindex(horas, fill_value=0)
    largo = min(largo, len(por_hora))
    sumas = por_hora.rolling(largo).sum().dropna()
    fin = int(sumas.idxmax()) + 1
    return fin - largo, fin


def evolucion(ventas: pd.DataFrame, por: str = "familia", medida: str = "cantidad", frecuencia: str = "W-MON",
              grupos: list[str] | None = None) -> pd.DataFrame:
    """Ventas por semana (o mes) de cada grupo: filas fechas, columnas grupos."""
    datos = ventas if grupos is None else ventas[ventas[por].isin(grupos)]
    tabla = (
        datos.groupby([pd.Grouper(key="fecha", freq=frecuencia, label="left", closed="left"), por], observed=True)[medida]
        .sum()
        .unstack(fill_value=0)
    )
    return tabla


def estacionalidad(ventas: pd.DataFrame, por: str = "familia", medida: str = "cantidad") -> pd.DataFrame:
    """Índice por mes de cada grupo: 1,2 quiere decir un 20 % más que su mes promedio.

    Se usa el promedio diario de cada mes, para que los meses incompletos no
    parezcan más flojos.
    """
    diario = ventas.groupby(["fecha", por], observed=True)[medida].sum().unstack(fill_value=0)
    por_mes = diario.groupby(diario.index.month).mean()
    return (por_mes / por_mes.mean()).T


def en_fechas_especiales(ventas: pd.DataFrame, pais: str | None, subdivision: str | None = None,
                         por: str = "familia", medida: str = "cantidad") -> pd.DataFrame:
    """Cuánto cambia la venta diaria de cada grupo en feriados y fechas comerciales.

    Compara el promedio diario en esos días con el de los días normales (sin
    distinguir el día de la semana: es una mirada simple). Devuelve una fila
    por grupo y una columna por fecha especial con al menos un día en los datos.
    """
    diario = ventas.groupby(["fecha", por], observed=True)[medida].sum().unstack(fill_value=0)
    dias = pd.DataFrame({"fecha": diario.index, "feriado": False, "cerrado": False})
    dias["feriado"] = dias["fecha"].isin(feriados(pais, sorted(set(dias["fecha"].dt.year)), subdivision))
    marcados = fechas_especiales.marcar(dias, {"comerciales": fechas_especiales.VARIABLES_COMERCIALES}, pais, subdivision)
    variables = [v for v in fechas_especiales.VARIABLES_FERIADO + fechas_especiales.VARIABLES_COMERCIALES
                 if v != "dia_cobro" and marcados[v].sum() > 0]
    normal = ~marcados[variables].any(axis=1).to_numpy() if variables else np.ones(len(dias), bool)
    base = diario[normal].mean()
    salida = pd.DataFrame(index=diario.columns)
    for variable in variables:
        en_fecha = marcados[variable].to_numpy() == 1
        nombre = f"{fechas_especiales.ETIQUETAS[variable]} ({en_fecha.sum()} días)"
        salida[nombre] = diario[en_fecha].mean() / base.replace(0, np.nan) - 1
    return salida


def por_lugar(ventas: pd.DataFrame, por: str = "familia", medida: str = "cantidad", lugares: int = 6) -> pd.DataFrame:
    """Parte de cada grupo en la venta de cada lugar (los `lugares` que más venden)."""
    principales = ventas.groupby("lugar")[medida].sum().nlargest(lugares).index
    tabla = ventas[ventas["lugar"].isin(principales)].groupby(["lugar", por], observed=True)[medida].sum().unstack(fill_value=0)
    return tabla.div(tabla.sum(axis=1), axis=0).loc[principales]


def suben_y_bajan(ventas: pd.DataFrame, por: str = "producto", medida: str = "cantidad", dias: int = 28,
                  minimo: float = 10, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara los últimos `dias` contra los `dias` anteriores.

    Devuelve los `n` que más subieron y los `n` que más bajaron, por la
    diferencia en unidades (o importe). Se ignoran los que vendieron menos de
    `minimo` en los dos períodos, para que no dominen los casos chicos.
    """
    fin = ventas["fecha"].max()
    corte = fin - pd.Timedelta(days=dias)
    inicio = corte - pd.Timedelta(days=dias)
    actual = ventas[ventas["fecha"] > corte].groupby(por, observed=True)[medida].sum()
    anterior = ventas[(ventas["fecha"] > inicio) & (ventas["fecha"] <= corte)].groupby(por, observed=True)[medida].sum()
    tabla = pd.DataFrame({"anterior": anterior, "actual": actual}).fillna(0)
    tabla = tabla[(tabla["anterior"] >= minimo) | (tabla["actual"] >= minimo)]
    tabla["diferencia"] = tabla["actual"] - tabla["anterior"]
    tabla["cambio"] = tabla["diferencia"] / tabla["anterior"].replace(0, np.nan)
    tabla = tabla.reset_index(names=por)
    suben = tabla[tabla["diferencia"] > 0].nlargest(n, "diferencia")
    bajan = tabla[tabla["diferencia"] < 0].nsmallest(n, "diferencia")
    return suben.reset_index(drop=True), bajan.reset_index(drop=True)


def pares(ventas: pd.DataFrame, n: int = 10, maximo_por_ticket: int = 20) -> pd.DataFrame:
    """Los pares de productos que más se compran en un mismo ticket.

    `de_los_tickets_con_a`: de los tickets con el primer producto, en qué parte
    estaba también el segundo. Se ignoran los tickets con más de
    `maximo_por_ticket` productos distintos (pedidos mayoristas).
    """
    if "ticket" not in ventas:
        return pd.DataFrame(columns=["producto_a", "producto_b", "tickets", "de_los_tickets_con_a"])
    por_ticket = ventas.groupby("ticket", observed=True)["producto"].agg(lambda s: sorted(set(map(str, s))))
    tickets_con = ventas.groupby("producto", observed=True)["ticket"].nunique()
    conteo: dict[tuple[str, str], int] = {}
    for productos_ticket in por_ticket:
        if 2 <= len(productos_ticket) <= maximo_por_ticket:
            for par in combinations(productos_ticket, 2):
                conteo[par] = conteo.get(par, 0) + 1
    if not conteo:
        return pd.DataFrame(columns=["producto_a", "producto_b", "tickets", "de_los_tickets_con_a"])
    tabla = pd.DataFrame([(a, b, c) for (a, b), c in conteo.items()], columns=["producto_a", "producto_b", "tickets"])
    tabla = tabla.nlargest(n, "tickets").reset_index(drop=True)
    # El producto menos vendido va primero: "de los tickets con A, en el X % también hay B" dice más así.
    invertir = tabla["producto_a"].map(tickets_con) > tabla["producto_b"].map(tickets_con)
    tabla.loc[invertir, ["producto_a", "producto_b"]] = tabla.loc[invertir, ["producto_b", "producto_a"]].to_numpy()
    tabla["de_los_tickets_con_a"] = tabla["tickets"] / tabla["producto_a"].map(tickets_con)
    return tabla


def _wape(real: pd.Series, predicho: pd.Series) -> float:
    return float(np.abs(real - predicho).sum() / real.sum()) if real.sum() else np.nan


def pronostico_familias(ventas: pd.DataFrame, semanas_prueba: int = 8) -> dict:
    """Pronóstico de unidades por familia y día para la semana siguiente a los datos.

    Se prueban dos métodos en las últimas semanas: repetir la semana anterior
    (baseline) y el promedio del mismo día en las 4 semanas anteriores. El
    pronóstico se muestra solo si el promedio le gana al baseline.
    """
    diario = ventas.groupby(["fecha", "familia"], observed=True)["cantidad"].sum().unstack(fill_value=0)
    fechas = pd.date_range(diario.index.min(), diario.index.max(), freq="D")
    diario = diario.reindex(fechas, fill_value=0)
    lunes = fechas[fechas.day_of_week == 0]
    # Semanas completas con 4 semanas previas de historia.
    completas = [s for s in lunes if s + pd.Timedelta(days=6) <= fechas.max() and s - pd.Timedelta(weeks=4) >= fechas.min()]
    prueba = completas[-semanas_prueba:]
    if len(prueba) < 4:
        return {"usar": False, "motivo": "pocas semanas de historia"}

    def predecir(semana: pd.Timestamp, metodo: str) -> pd.DataFrame:
        dias = pd.date_range(semana, periods=7, freq="D")
        if metodo == "semana_anterior":
            return diario.reindex(dias - pd.Timedelta(weeks=1)).set_axis(dias)
        previas = [diario.reindex(dias - pd.Timedelta(weeks=k)).set_axis(dias) for k in range(1, 5)]
        return sum(previas) / 4

    errores = {}
    for metodo in ("semana_anterior", "promedio_4_semanas"):
        reales = pd.concat([diario.loc[pd.date_range(s, periods=7, freq="D")] for s in prueba])
        predichos = pd.concat([predecir(s, metodo) for s in prueba])
        errores[metodo] = _wape(reales.to_numpy().ravel(), predichos.to_numpy().ravel())
    ultimo_lunes = lunes[-1] if fechas.max() >= lunes[-1] + pd.Timedelta(days=6) else lunes[-1] - pd.Timedelta(weeks=1)
    siguiente = ultimo_lunes + pd.Timedelta(weeks=1)
    resultado = {
        "usar": errores["promedio_4_semanas"] < errores["semana_anterior"],
        "error_baseline": errores["semana_anterior"],
        "error_promedio": errores["promedio_4_semanas"],
        "semanas_prueba": len(prueba),
        "semana": siguiente,
    }
    resultado["motivo"] = "le gana al baseline" if resultado["usar"] else "no le gana al baseline"
    resultado["pronostico"] = predecir(siguiente, "promedio_4_semanas").round(0)
    return resultado


def _plural(dia: str) -> str:
    return dia if dia.endswith("s") else dia + "s"


def resumen(ventas: pd.DataFrame, medida: str = "cantidad") -> list[str]:
    """Dos frases para arriba de la pestaña."""
    if ventas.empty:
        return []
    frases = []
    por_dia = ventas.groupby("dia_semana")[medida].sum()
    dia = int(por_dia.idxmax())
    del_dia = ventas[ventas["dia_semana"] == dia]
    franja = franja_principal(del_dia)
    if franja:
        en_franja = del_dia[del_dia["hora"].between(franja[0], franja[1] - 1)]
        familias = en_franja.groupby("familia", observed=True)[medida].sum()
        if not familias.empty:
            familia = familias.idxmax()
            frases.append(
                f"Los {_plural(NOMBRES_DIA[dia].lower())} de {franja[0]} a {franja[1]} h es cuando más se vende, y lo que más "
                f"sale es la familia «{familia}» ({familias.max() / familias.sum():.0%} de esa franja).".replace("%", " %")
            )
    suben, _ = suben_y_bajan(ventas, "producto", medida, n=1)
    if not suben.empty:
        fila = suben.iloc[0]
        if pd.notna(fila["cambio"]):
            cambio = f" (+{fila['cambio']:.0%})".replace("%", " %")
        else:
            cambio = f" ({fila['actual']:,.0f} unidades; no se vendía en las 4 semanas anteriores)".replace(",", ".")
        frases.append(f"El producto que más creció en las últimas 4 semanas es «{fila['producto']}»{cambio}.")
    return frases
