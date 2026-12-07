"""Uso semanal: entrenar una vez y pronosticar cada semana.

- `entrenar` evalúa los métodos con backtesting, elige el mejor para cada
  sucursal y lo guarda ya entrenado con toda la historia.
- `pronosticar` carga lo guardado y pronostica una semana, sin reentrenar.
"""

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from forecast_demanda import calendario, calibracion, datos, dotacion, evaluacion, features
from forecast_demanda.adaptadores import cargar_agregado
from forecast_demanda.config import ruta_proyecto
from forecast_demanda.modelos import crear_metodo


def preparar_serie(config: dict) -> tuple[pd.DataFrame, dict]:
    """Carga las transacciones y arma la serie horaria con su horario."""
    return datos.construir_serie(cargar_agregado(config), config["calendario"])


def _ruta_modelo(config: dict) -> Path:
    carpeta = ruta_proyecto(config, config["salidas"]["carpeta_modelos"])
    return carpeta / f"{config['id']}.joblib"


def entrenar(config: dict) -> dict:
    """Evalúa, elige y entrena el método de cada sucursal; lo guarda en disco.

    Devuelve el artefacto guardado (métodos, horarios, métricas y backtest).
    """
    serie, horarios = preparar_serie(config)
    artefacto = entrenar_serie(serie, horarios, config)
    backtest = artefacto.pop("backtest")
    ruta = _ruta_modelo(config)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artefacto, ruta)
    artefacto["backtest"] = backtest
    return artefacto


def _con_features(serie: pd.DataFrame, config: dict) -> pd.DataFrame:
    return features.agregar_features(
        serie,
        config["demanda"]["variable"],
        config.get("fechas_especiales"),
        config["calendario"].get("pais_feriados"),
        config["calendario"].get("subdivision_feriados"),
    )


def entrenar_serie(serie: pd.DataFrame, horarios: dict, config: dict) -> dict:
    """Igual que `entrenar`, pero a partir de una serie ya armada y sin guardar.

    Lo usa la app web, que recibe los datos en memoria.
    """
    tabla = _con_features(serie, config)
    config_modelo = config["modelo"]
    columnas_con = features.columnas_modelo(config)
    columnas_sin = list(features.FEATURES)
    config_fechas = config.get("fechas_especiales", {})
    usar_fechas = config_fechas.get("usar", "auto")
    mejora_minima = config_fechas.get("mejora_minima", 0.002)

    metodos, metricas, backtests, ajustes, calibraciones, decisiones = {}, {}, [], {}, [], {}
    for sucursal, del_local in tabla.groupby("sucursal"):
        modelables = del_local[features.filas_modelables(del_local)]
        semanas_historia = modelables["semana"].nunique()
        if modelables.empty:
            raise ValueError(
                f"La sucursal {sucursal} tiene muy poca historia: hacen falta al menos 6 semanas de ventas."
            )

        if semanas_historia < config_modelo["semanas_historia_minima"] + config_modelo["semanas_prueba"]:
            # Poca historia para evaluar y entrenar un modelo: se usa el
            # baseline más robusto, sin backtesting.
            elegido = "promedio_4sem"
            columnas = columnas_sin
            print(f"[{sucursal}] {semanas_historia} semanas de historia: se usa {elegido}.")
        else:
            columnas, decisiones[sucursal] = _elegir_variables(
                del_local, config_modelo, columnas_sin, columnas_con, usar_fechas, mejora_minima
            )
            resultado = evaluacion.backtest(del_local, config_modelo, columnas=columnas)
            if config_modelo.get("calibrar", True):
                resultado, cobertura = calibracion.calibrar_backtest(
                    resultado, evaluacion.METODOS, config_modelo["cuantiles"],
                    config_modelo.get("semanas_minimas_calibracion", 2),
                )
                calibraciones.append(cobertura)
            metricas[sucursal] = evaluacion.tabla_metricas(resultado)
            backtests.append(resultado)
            elegido = evaluacion.elegir_metodo(metricas[sucursal])
            if config_modelo.get("calibrar", True):
                ajustes[sucursal] = calibracion.ajustes_finales(resultado, elegido, config_modelo["cuantiles"])
            print(f"[{sucursal}] métricas de backtesting:\n{metricas[sucursal].round(3)}")
            print(f"[{sucursal}] método elegido: {elegido}")

        metodo = crear_metodo(elegido, config_modelo["cuantiles"], config_modelo["semilla"], columnas)
        metodos[sucursal] = metodo.fit(modelables)

    return {
        "config_id": config.get("id", ""),
        "entrenado_el": datetime.now().isoformat(timespec="seconds"),
        "ultima_fecha_datos": serie["fecha_hora"].max(),
        "metodos": metodos,
        "horarios": horarios,
        "metricas": metricas,
        "backtest": pd.concat(backtests, ignore_index=True) if backtests else None,
        # Ajuste de los cuantiles superiores por sucursal, y la cobertura antes y
        # después de calibrar en las semanas de prueba.
        "ajustes_cuantiles": ajustes,
        "calibracion": pd.concat(calibraciones, ignore_index=True) if calibraciones else None,
        # Si se usaron las variables de feriados y fechas comerciales, y por qué.
        "fechas_especiales": decisiones,
    }


def _elegir_variables(
    datos: pd.DataFrame,
    config_modelo: dict,
    columnas_sin: list[str],
    columnas_con: list[str],
    usar,
    mejora_minima: float = 0.002,
) -> tuple[list[str], dict]:
    """Decide si el modelo usa las variables de fechas especiales.

    Con `usar: "auto"` se prueban las dos versiones del gradient boosting en
    las semanas pasadas (solo el P50, para que sea rápido) y se usan las
    fechas especiales solo si bajan el error al menos `mejora_minima` (0,2
    puntos de WAPE por defecto). Así una diferencia por azar no agrega
    variables. No siempre ayudan: en las demos casi no cambian nada.
    """
    if columnas_con == columnas_sin or usar is False:
        return columnas_sin, {"usadas": False, "motivo": "desactivadas"}
    if usar is True:
        return columnas_con, {"usadas": True, "motivo": "activadas en la configuración"}
    rapido = {**config_modelo, "cuantiles": [0.5]}
    errores = {}
    for nombre, columnas in (("sin", columnas_sin), ("con", columnas_con)):
        prueba = evaluacion.backtest(datos, rapido, ["gradient_boosting"], columnas)
        errores[nombre] = evaluacion.wape(prueba["real"], prueba["gradient_boosting_p50"])
    usadas = errores["con"] <= errores["sin"] - mejora_minima
    decision = {
        "usadas": usadas,
        "motivo": "bajan el error" if usadas else "no bajan el error",
        "error_sin": errores["sin"],
        "error_con": errores["con"],
    }
    return (columnas_con if usadas else columnas_sin), decision


def semana_por_defecto(serie: pd.DataFrame) -> pd.Timestamp:
    """El lunes siguiente a la última semana completa de datos."""
    tabla = serie.assign(semana=features.inicio_semana(serie["fecha_hora"]))
    ultima_completa = evaluacion.semanas_prueba(tabla, 1)[0]
    return ultima_completa + pd.Timedelta(days=7)


def _grilla_futura(sucursal: str, semana: pd.Timestamp, horario: dict, config: dict) -> pd.DataFrame:
    """Horas de la semana a pronosticar, con su calendario (sin demanda)."""
    grilla = pd.DataFrame({"fecha_hora": pd.date_range(semana, periods=features.HORAS_SEMANA, freq="h")})
    grilla["sucursal"] = sucursal
    cal = config["calendario"]
    fechas_feriado = calendario.feriados(
        cal.get("pais_feriados"), [semana.year, semana.year + 1], cal.get("subdivision_feriados")
    )
    grilla = calendario.marcar_calendario(
        grilla, horario, fechas_feriado, cal.get("dias_cerrados"), cal.get("cierra_en_feriados", True)
    )
    grilla["abierto"] = grilla["en_horario"] & ~grilla["cerrado"]
    return grilla


def pronosticar(config: dict, semana: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Pronostica una semana completa con los métodos guardados.

    Devuelve una fila por hora abierta con demanda_p50, demanda_p80,
    personas_sugeridas y el método usado.
    """
    artefacto = joblib.load(_ruta_modelo(config))
    serie, _ = preparar_serie(config)
    return pronosticar_serie(artefacto, serie, config, semana)


def pronosticar_serie(
    artefacto: dict, serie: pd.DataFrame, config: dict, semana: str | pd.Timestamp | None = None
) -> pd.DataFrame:
    """Igual que `pronosticar`, con el artefacto y la serie ya en memoria.

    Por defecto pronostica la semana siguiente a los datos. Se puede pedir una
    semana posterior: las semanas intermedias se completan con su propio
    pronóstico P50 y se pronostica a partir de ahí. La precisión medida en el
    backtesting vale para la semana siguiente; más adelante, el error crece.
    """
    defecto = semana_por_defecto(serie)
    semana = defecto if semana is None else pd.Timestamp(semana)
    if semana.day_of_week != 0:
        raise ValueError(f"La semana debe empezar un lunes; {semana:%Y-%m-%d} no lo es.")
    for intermedia in pd.date_range(defecto, semana - pd.Timedelta(days=7), freq="7D"):
        serie = _completar_con_pronostico(artefacto, serie, config, intermedia)
    return _pronosticar_semana(artefacto, serie, config, semana)


def _completar_con_pronostico(artefacto: dict, serie: pd.DataFrame, config: dict, semana: pd.Timestamp) -> pd.DataFrame:
    """Agrega a la serie las horas de `semana` que faltan, con el pronóstico P50 como demanda."""
    pronostico = _pronosticar_semana(artefacto, serie, config, semana)
    nuevas = []
    for sucursal in artefacto["metodos"]:
        grilla = _grilla_futura(sucursal, semana, artefacto["horarios"][sucursal], config)
        del_local = pronostico.loc[pronostico["sucursal"] == sucursal, ["fecha_hora", "demanda_p50"]]
        grilla = grilla.merge(del_local, on="fecha_hora", how="left")
        grilla["tickets"] = grilla["demanda_p50"].where(grilla["abierto"], 0).fillna(0)
        grilla["unidades"] = grilla["tickets"]
        conocidas = serie.loc[serie["sucursal"] == sucursal, "fecha_hora"]
        nuevas.append(grilla[~grilla["fecha_hora"].isin(conocidas)].drop(columns="demanda_p50"))
    return pd.concat([serie, *nuevas], ignore_index=True).sort_values(["sucursal", "fecha_hora"], ignore_index=True)


def _pronosticar_semana(artefacto: dict, serie: pd.DataFrame, config: dict, semana: pd.Timestamp) -> pd.DataFrame:
    salidas = []
    for sucursal, metodo in artefacto["metodos"].items():
        historia = serie[(serie["sucursal"] == sucursal) & (serie["fecha_hora"] < semana)]
        futura = _grilla_futura(sucursal, semana, artefacto["horarios"][sucursal], config)
        # Si entre el final de los datos y la semana pedida faltan horas, se
        # completan como desconocidas para que los rezagos queden alineados.
        rango = pd.DataFrame({"fecha_hora": pd.date_range(historia["fecha_hora"].min(), semana - pd.Timedelta(hours=1), freq="h")})
        historia = rango.merge(historia, on="fecha_hora", how="left")
        historia["sucursal"] = sucursal
        historia["abierto"] = historia["abierto"].astype("boolean").fillna(False).astype(bool)
        historia["cerrado"] = historia["cerrado"].astype("boolean").fillna(False).astype(bool)
        historia["fecha"] = historia["fecha_hora"].dt.normalize()

        tabla = _con_features(pd.concat([historia, futura], ignore_index=True), config)
        a_pronosticar = tabla[(tabla["semana"] == semana) & tabla["abierto"]]
        pronostico = metodo.predict(a_pronosticar)
        if artefacto.get("ajustes_cuantiles", {}).get(sucursal):
            pronostico = calibracion.aplicar_al_pronostico(pronostico, artefacto["ajustes_cuantiles"][sucursal])
        pronostico = dotacion.agregar_dotacion(pronostico, config["dotacion"])
        pronostico["sucursal"] = sucursal
        pronostico["fecha_hora"] = a_pronosticar["fecha_hora"]
        pronostico["metodo"] = getattr(metodo, "nombre", "")
        salidas.append(pronostico)

    resultado = pd.concat(salidas, ignore_index=True)
    resultado["fecha"] = resultado["fecha_hora"].dt.normalize()
    resultado["hora"] = resultado["fecha_hora"].dt.hour
    return resultado.rename(columns={"p50": "demanda_p50", "p80": "demanda_p80"})
