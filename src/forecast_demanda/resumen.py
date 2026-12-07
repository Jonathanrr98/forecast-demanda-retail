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
