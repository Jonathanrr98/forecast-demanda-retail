"""Frases en lenguaje simple a partir de los resultados, para quien arma los turnos."""

import pandas as pd

from forecast_demanda.graficos import NOMBRES_DIA


def _miles(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _personas(n: int) -> str:
    return f"{n} {'persona' if n == 1 else 'personas'}"


def _bloque_mas_largo(horas: list[int]) -> tuple[int, int]:
    """El tramo de horas seguidas más largo: (primera hora, hora de fin)."""
    horas = sorted(horas)
    mejor = actual = (horas[0], horas[0] + 1)
    for hora in horas[1:]:
        actual = (actual[0], hora + 1) if hora == actual[1] else (hora, hora + 1)
        if actual[1] - actual[0] > mejor[1] - mejor[0]:
            mejor = actual
    return mejor


def resumen_de_la_semana(tabla: pd.DataFrame, nombre: str = "clientes") -> list[str]:
    """Dos o tres frases sobre el plan de una sucursal.

    `tabla` es el plan de una semana (fecha, hora, demanda_p50, personas_sugeridas).
    """
    por_dia = tabla.groupby("fecha")["demanda_p50"].sum()
    fecha_pico = pd.Timestamp(por_dia.idxmax())
    fecha_calma = pd.Timestamp(por_dia.idxmin())
    dia_pico = NOMBRES_DIA[fecha_pico.day_of_week].lower()

    frases = [f"La semana que viene, el día más cargado es el {dia_pico}, con unos {_miles(por_dia.max())} {nombre}."]

    del_dia = tabla[pd.to_datetime(tabla["fecha"]) == fecha_pico]
    maximo = int(del_dia["personas_sugeridas"].max())
    inicio, fin = _bloque_mas_largo(del_dia.loc[del_dia["personas_sugeridas"] == maximo, "hora"].tolist())
    resto = del_dia.loc[~del_dia["hora"].between(inicio, fin - 1), "personas_sugeridas"]
    if resto.empty or resto.nunique() == 1 and int(resto.iloc[0]) == maximo:
        frases.append(f"Ese día conviene tener {_personas(maximo)} durante todo el horario.")
    elif resto.nunique() == 1:
        frases.append(
            f"Ese día, entre las {inicio} y las {fin} h conviene tener {_personas(maximo)}. "
            f"El resto del día alcanza con {int(resto.iloc[0])}."
        )
    else:
        frases.append(
            f"Ese día, entre las {inicio} y las {fin} h conviene tener {_personas(maximo)}. "
            f"El resto del día, entre {int(resto.min())} y {int(resto.max())} según la hora."
        )

    if fecha_calma != fecha_pico:
        dia_calma = NOMBRES_DIA[fecha_calma.day_of_week].lower()
        frases.append(f"El día más tranquilo es el {dia_calma}, con unos {_miles(por_dia.min())} {nombre}.")
    return frases


def frase_intercambio(horas_plan: float, horas_fija: float, corto_plan: float, corto_fija: float, fijas: int) -> str:
    """Explica qué gana y qué cede el plan frente a una dotación fija.

    Los porcentajes de horas cortas van de 0 a 1.
    """
    cambio_horas = (horas_plan - horas_fija) / horas_fija
    puntos = round((corto_plan - corto_fija) * 100)
    base = f"poner {_personas(fijas)} todo el día"
    if cambio_horas <= 0:
        inicio = f"Este plan usa un {abs(cambio_horas):.0%} menos de horas de trabajo que {base}"
    else:
        inicio = f"Este plan usa un {cambio_horas:.0%} más de horas de trabajo que {base}"
    inicio = inicio.replace("%", " %")
    if puntos > 0:
        cola = (
            f", a cambio de {puntos} {'punto' if puntos == 1 else 'puntos'} más de horas cortas de personal "
            f"({corto_plan:.0%} contra {corto_fija:.0%})."
        )
    elif puntos < 0:
        cola = f", y además queda corto en menos horas ({corto_plan:.0%} contra {corto_fija:.0%})."
    else:
        cola = f", con las mismas horas cortas de personal ({corto_plan:.0%})."
    return inicio + cola.replace("%", " %")


def _dia(fecha: pd.Timestamp) -> str:
    return f"{NOMBRES_DIA[fecha.day_of_week].lower()} {fecha:%d/%m}"


def _tramos(fechas: list[pd.Timestamp]) -> str:
    """[lun, mar, mié, vie] -> 'del lunes 04/05 al miércoles 06/05 y el viernes 08/05'."""
    tramos, inicio, fin = [], fechas[0], fechas[0]
    for fecha in fechas[1:] + [None]:
        if fecha is not None and fecha - fin == pd.Timedelta(days=1):
            fin = fecha
            continue
        tramos.append(f"el {_dia(inicio)}" if inicio == fin else f"del {_dia(inicio)} al {_dia(fin)}")
        if fecha is not None:
            inicio = fin = fecha
    return tramos[0] if len(tramos) == 1 else ", ".join(tramos[:-1]) + " y " + tramos[-1]


def frase_fechas_especiales(etiquetas: dict[pd.Timestamp, list[str]], en_el_modelo: bool | None) -> str | None:
    """Avisa qué días de la semana son especiales y si el pronóstico los tiene en cuenta.

    `etiquetas` es {fecha: ["🎉 Feriado", ...]}. `en_el_modelo`: True si el
    modelo usa las variables de fechas especiales, False si se probaron y no
    mejoraban el error, None si no se probaron.
    """
    if not etiquetas:
        return None
    por_marca: dict[str, list[pd.Timestamp]] = {}
    for fecha, marcas in sorted(etiquetas.items()):
        for marca in marcas:
            por_marca.setdefault(marca, []).append(pd.Timestamp(fecha))
    frase = "Fechas especiales: " + "; ".join(f"{marca} {_tramos(dias)}" for marca, dias in por_marca.items()) + "."
    if en_el_modelo:
        frase += " El pronóstico las tiene en cuenta porque en las semanas pasadas mejoraban el resultado."
    elif en_el_modelo is False:
        frase += (
            " En tus datos pasados estas fechas no cambiaban la demanda de forma clara, así que el "
            "pronóstico las trata como días normales. Revisa esos días por si esta vez es distinto."
        )
    return frase
