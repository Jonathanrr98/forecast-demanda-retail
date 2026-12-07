# forecast-demanda-retail

**Saber cuántos clientes van a llegar en cada hora, para armar turnos que no queden cortos ni sobrados.**

Este proyecto pronostica la demanda por hora de un comercio para la semana siguiente y la traduce en **cuántas personas hacen falta en cada franja horaria**. La salida es un CSV simple, pensado para alimentar un planificador de turnos.

![Mapa de calor de la demanda](reports/figures/01_mapa_calor.png)

### Probarlo en línea

**👉 [pronostico-demanda-dotacion.streamlit.app](https://pronostico-demanda-dotacion.streamlit.app)**

La app web permite probarlo con dos demos o con **las ventas de tu propio comercio**, sin instalar nada:

1. **Sube tus ventas** en CSV o Excel, tal como salen de la caja: una fila por venta (con o sin número de ticket) o totales por hora. Las columnas se reconocen por su nombre y se pueden corregir.
2. **Revisa cómo se leyeron**: período, filas descartadas y por qué, y el horario detectado de cada día, antes de pronosticar.
3. **Ajusta y descarga**: capacidad por persona o Erlang C, el tipo de plan (ajustado, con margen o prudente), y opcionalmente el costo de una hora de trabajo. Obtienes las horas-persona de la semana, la comparación con una dotación fija y el Excel y el CSV del plan.
4. **Arma los turnos**: indica a qué hora cambia el turno y la app sugiere cuántas personas poner en cada uno, con lo que cuesta cubrir cada turno con su hora más exigente frente a ajustar hora a hora.
5. **Marca las fechas especiales**: feriados del país, fechas comerciales (días de cobro, previa de Navidad, Día de la Madre...) y eventos cerca del local, como un partido o una obra.
6. **Mira qué se vende y cuándo**: si el archivo trae el producto, una pestaña muestra los rankings por producto y familia, a qué hora se vende cada cosa, cómo se mueve en el año, qué productos suben o bajan y cuáles se compran juntos.

También se puede elegir planificar una o dos semanas más adelante, y **descargar la configuración** usada (`mi_comercio.yaml`) para correr lo mismo cada semana con la línea de comandos.

El archivo se procesa en memoria y no se guarda. Para que los datos no salgan de tu computadora, puedes correr la app localmente:

```bash
streamlit run app.py
```

---

## Resultados

Backtesting con origen móvil: en cada una de las últimas 10 semanas completas se entrenó solo con el pasado y se pronosticó la semana entera, hora por hora, como si fuera el domingo anterior. Métricas sobre 590 horas abiertas.

| método | MAE (pedidos/hora) | WAPE | cobertura del P80 sin corregir |
|---|---:|---:|---:|
| Naive estacional (misma hora, semana anterior) | 3,45 | 37,0 % | 79,8 % |
| Promedio de las últimas 4 semanas | 3,08 | 33,0 % | 74,2 % |
| **Gradient boosting por cuantiles** | **2,77** | **29,7 %** | 75,3 % |

- El modelo reduce el error un **9,8 %** frente al mejor baseline y le gana en **9 de las 10 semanas**. La ventaja es clara en el pico de noviembre (26,3 % contra 30,8 % de WAPE) y chica en temporada normal (34,2 % contra 35,9 %).
- Con unos 9 pedidos por hora, buena parte del error que queda es azar: si las llegadas fueran Poisson, incluso un pronóstico perfecto del promedio tendría un MAE cercano a 2,3.
- Sin corregir, el P80 cubría el 75 % de las horas, **algo menos del 80 % que promete**: el modelo era levemente optimista. Por eso se agregó una corrección del margen (ver abajo).

### Corrección del margen (P80 y P90)

Los cuantiles superiores se corrigen con un **ajuste conformal simple**: se mide cuánto se quedaron cortos en semanas ya conocidas y se les suma lo necesario, escalado con la raíz del P50. Para medirlo sin hacer trampa, cada semana de prueba se corrigió **solo con las semanas de prueba anteriores**; las dos primeras quedan sin corregir y no se cuentan.

| | promete | sin corregir | corregido |
|---|---:|---:|---:|
| Tienda online, P80 (8 semanas) | 80 % | 75,2 % | **79,9 %** |
| Tienda online, P90 (8 semanas) | 90 % | 84,7 % | **89,8 %** |
| Panadería, P80 (6 semanas) | 80 % | 76,3 % | **81,3 %** |
| Panadería, P90 (6 semanas) | 90 % | 85,6 % | **91,7 %** |

La corrección no cambia el P50, así que el error del pronóstico (WAPE) es el mismo.

### Feriados y fechas comerciales: se probaron y no mejoran

Se agregaron como variables del modelo los feriados (el día, la víspera y el día posterior) y fechas comerciales configurables: días de cobro, la semana previa a Navidad y a Reyes, el Día de la Madre y del Padre, el inicio de clases y el aguinaldo. Para que entraran varios feriados, se compararon en una prueba más larga (`scripts/comparar_fechas_especiales.py`):

| WAPE del P50 | sin fechas especiales | con feriados | con feriados y fechas comerciales |
|---|---:|---:|---:|
| Tienda online, 51 semanas | **35,9 %** | 36,0 % | 36,0 % |
| ↳ solo feriados y días cercanos (107 h) | **49,0 %** | 49,8 % | 50,3 % |
| Panadería, 16 semanas | **38,0 %** | 38,0 % | 38,1 % |
| ↳ solo feriados y días cercanos (60 h) | 51,7 % | 51,0 % | **50,6 %** |

**No mejoran de forma clara.** La tienda online cierra en los feriados (ya se trataban como días cerrados) y la panadería tiene pocos en el período. Por eso el sistema **las prueba en cada comercio y las usa solo si bajan el error al menos 0,2 puntos** (`fechas_especiales.usar: auto`). En las dos demos quedan fuera. En un comercio con más feriados abiertos, como en Uruguay, el resultado puede ser otro. Igual se marcan en el plan (por ejemplo, "🎉 Feriado el viernes 14/04"), para que quien arma los turnos revise esos días.

![Demanda real frente al pronóstico](reports/figures/02_real_vs_pronostico.png)

*Se muestra la semana con el error mediano, no la mejor.*

### El costo de equivocarse

Sobre las mismas 10 semanas, se comparó la dotación de cada plan con la que realmente hacía falta, con un supuesto de 6 pedidos por persona y por hora:

| plan | horas-persona | horas con dotación insuficiente |
|---|---:|---:|
| Fijo: 2 personas siempre | 1.180 | 27,8 % |
| Fijo: 3 personas siempre | 1.770 | 4,7 % |
| Plan ajustado (P50) | 1.181 | 19,3 % |
| P80 sin corregir | 1.448 | 7,6 % |
| **Plan con margen (P80 corregido)** | **1.495** | **7,1 %** |
| Plan prudente (P90 corregido) | 1.681 | 3,1 % |

- Con las **mismas horas-persona** que una dotación fija de 2, repartirlas según el pronóstico baja las horas cortas de 27,8 % a 19,3 %.
- Planificar con el **plan con margen** en lugar del ajustado baja las horas cortas de 19,3 % a 7,1 %, a cambio de un 27 % más de horas-persona.
- El plan con margen usa un **16 % menos de horas-persona** que poner 3 personas siempre, aunque queda corto en algunas horas más (7,1 % contra 4,7 %).
- El **plan prudente** usa un 5 % menos de horas-persona que 3 personas fijas **y** queda corto en menos horas (3,1 % contra 4,7 %).

![De la demanda a las personas](reports/figures/03_dotacion_dia.png)

### Validación con un comercio físico

Para comprobar que el sistema no quedó hecho a medida de un solo conjunto de datos, se lo probó con una **panadería de Edimburgo** con atención en mostrador (ver [notebook 04](notebooks/04_validacion_panaderia.ipynb)). Se cargó solo con un archivo de configuración, sin código específico para esa fuente.

- El patrón es muy distinto: en la panadería el día más fuerte es el **sábado**, cuando la tienda online casi no vende. El horario de cada día se detectó solo.
- Con apenas 23 semanas de historia, el modelo le gana al mejor baseline **por poco**: 35,4 % contra 37,4 % de WAPE, y gana en 6 de 8 semanas. Sin un año completo de datos no puede aprender la estacionalidad anual.
- Con dotación por Erlang C y el margen corregido, el plan con margen deja cortas el 3,0 % de las horas y usa un 18 % menos de horas-persona que poner siempre 2 personas (que en este período no quedó corto nunca).

---

### Qué se vende y cuándo

La pestaña de productos usa las ventas línea por línea. Las familias se toman de los datos; si no vienen, se proponen por palabras clave de la descripción (en español e inglés) y el usuario las corrige o sube su tabla `producto → familia`. Muestra:
- rankings de productos y familias, en unidades o importe, con filtros por fecha, día, franja y lugar;
- un mapa de calor día por hora del producto o la familia elegida;
- la evolución semanal, un índice por mes y el cambio en feriados y fechas comerciales;
- la comparación entre lugares, los productos que suben y bajan y los pares que se compran juntos.

**Pronóstico de unidades por familia:** se muestra solo si le gana a repetir la semana anterior en las últimas 8 semanas. En las demos le gana: en la panadería se equivoca en un 23 % contra un 28 % del baseline, y en la tienda online en un 44 % contra un 47 %. Es un promedio simple del mismo día en las 4 semanas anteriores: sirve para preparar mercadería, no reemplaza a un modelo de reposición.

## Datos y limitaciones

**Demo principal: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)** (UCI Machine Learning Repository, CC BY 4.0). Transacciones de una tienda online del Reino Unido entre diciembre de 2009 y diciembre de 2011.

- La demanda se mide como **pedidos (facturas) únicos por hora**, como aproximación a "clientes que atender". También se guardan las unidades por hora.
- Particularidades resueltas:
  - **las dos hojas del Excel se superponen** del 1 al 9 de diciembre de 2010 (22.523 filas repetidas);
  - cancelaciones, cantidades no positivas y precios no positivos;
  - **sábados sin atención**: hubo ventas un solo sábado en dos años;
  - **los jueves se atiende hasta las 20**;
  - cierre de fin de año y feriados bancarios.
- **Limitación importante:** es una mayorista online, con unas 280 unidades por pedido. La traducción a personas es **ilustrativa**: la capacidad por persona es un supuesto, no una medición.

**Validación: [The Bread Basket](https://www.openml.org/d/43422)** (OpenML 43422, CC0). Tickets de una panadería de Edimburgo entre octubre de 2016 y abril de 2017.

---

## Cómo funciona

```
transacciones ─► adaptador ─► formato estándar ─► serie por hora ─► variables ─► modelo ─► P50 / P80 / P90 ─► personas ─► CSV + Excel
 (cualquier fuente)            fecha_hora,        con horario y      calendario    elegido por
                               ticket_id, ...     días cerrados      y rezagos     backtesting
```

- **Adaptadores.** Cada fuente se convierte a un formato estándar con las columnas `fecha_hora`, `ticket_id`, y opcionalmente `unidades` y `sucursal`. Hay un adaptador para UCI y uno **genérico para CSV o Parquet**, que se configura con un mapeo de columnas. Este último es el que usaría la exportación de la caja de un comercio real.
- **Horario y cierres.** El horario de cada día de la semana se detecta desde los datos, o se fija en la configuración. Los días sin ventas se marcan como cerrados y no se modelan, para no enseñarle al modelo una "demanda 0" que en realidad fue un cierre.
- **Sin fugas de información.** Se pronostica la semana completa con lo que se sabe el domingo anterior: todas las variables miran al menos 7 días atrás. Un test lo verifica.
- **Modelo.** `HistGradientBoostingRegressor` de scikit-learn con pérdida por cuantiles (P50, P80 y P90), con el margen corregido por un ajuste conformal. Usa variables de calendario (hora, día, semana del año, mes, cercanía a Navidad y a feriados) y rezagos de 1 a 4 semanas. Las variables de feriados y fechas comerciales se suman solo si mejoran el backtesting. Los hiperparámetros no se ajustaron con las semanas de prueba.
- **Eventos cerca del local.** En la app se cargan partidos, ferias, obras o promociones (tabla editable o CSV con `fecha, hora_inicio, hora_fin, nombre, tipo, impacto`). Si hay al menos 2 días pasados con eventos del mismo tipo, el efecto se **mide** comparando esas horas con el promedio de las 4 semanas anteriores. Si no, se aplica el impacto que indicó el usuario y la app lo muestra como **ajuste manual**. No es una variable del modelo porque un evento ocupa pocas horas y el gradient boosting no puede aprender de tan pocos casos.
- **Elección automática.** Para cada sucursal se usa el método con menor error en el backtesting. Si el modelo no le gana a un baseline, se usa el baseline. Con poca historia se usa el promedio de 4 semanas.
- **Dotación.** Hay dos métodos configurables:
  - `capacidad`: `personas = max(mínimo, ceil(demanda_P80 / capacidad))`;
  - `erlang_c`: la menor cantidad de personas con la que, por ejemplo, el 80 % de los clientes espera menos de 3 minutos.

### Salida para el planificador de turnos

`outputs/dotacion_sugerida.csv`, una fila por franja horaria abierta:

| columna | tipo | descripción |
|---|---|---|
| `sucursal` | texto | nombre de la sucursal |
| `fecha` | AAAA-MM-DD | día |
| `hora` | entero 0-23 | inicio de la franja de una hora |
| `demanda_p50` | decimal | demanda esperada (mediana) |
| `demanda_p80` | decimal | demanda con margen (percentil 80) |
| `personas_sugeridas` | entero | personas para esa franja |
| `metodo` | texto | método de pronóstico usado |

```
sucursal,fecha,hora,demanda_p50,demanda_p80,personas_sugeridas,metodo
principal,2011-12-05,8,5.6,7.3,2,gradient_boosting
principal,2011-12-05,9,7.6,9.4,2,gradient_boosting
```

Si en la app se cargan eventos, se suma una columna `evento` al final; las columnas anteriores no cambian.

También se genera `outputs/dotacion_semanal.xlsx`, **listo para imprimir y pegar en la cartelera** (A4, ajustado al ancho de la página):
- **Semana:** la grilla de días por horas con las personas de cada franja, coloreada según la carga, con los feriados y eventos marcados;
- **Resumen** por día y, si se configuran los cambios de turno, **Turnos**;
- **una hoja por día** con cada franja, lo esperado y las personas.

---

## Cómo reproducirlo

Requiere Python 3.11 o superior (probado con 3.14).

```bash
python -m venv .venv
.venv\Scripts\activate          # en Linux o macOS: source .venv/bin/activate
pip install -r requirements-dev.txt   # app, notebooks y tests
```

(`requirements.txt` instala solo lo que necesita la app web.)

Todo el proceso (descarga, backtesting, entrenamiento, pronóstico, CSV, Excel y gráficos) se ejecuta con un solo comando:

```bash
python -m forecast_demanda.pipeline --config configs/demo_uci.yaml
python -m forecast_demanda.pipeline --config configs/panaderia_edimburgo.yaml
```

Uso semanal, con el comando instalado:

```bash
forecast-demanda entrenar    --config configs/demo_uci.yaml
forecast-demanda pronosticar --config configs/demo_uci.yaml --semana 2011-11-28
```

Tests:

```bash
pytest
```

Los datos se descargan solos en `data/raw/` y no se suben al repositorio. Las semillas son fijas: los resultados y los gráficos se reproducen exactamente.

### Adaptarlo a otro comercio

La forma más simple es subir el archivo a la app, revisar cómo se leyó y descargar la configuración desde la pestaña **Descargas**. A mano:

1. Exportar las ventas a CSV o Excel con, al menos, la fecha y hora de cada venta. El número de ticket hace falta solo si una venta ocupa varias filas. También sirve un archivo de totales por hora (`tipo: totales_por_hora`, con la columna `cantidad`).
2. Copiar `configs/panaderia_edimburgo.yaml` y ajustar:
   - el mapeo de columnas;
   - el país de los feriados, por ejemplo `UY`;
   - las fechas comerciales (`fechas_especiales`), por ejemplo los días de cobro;
   - si el comercio abre en feriados;
   - la capacidad por persona y el método de dotación;
   - opcionalmente, `cambios_de_turno` (por ejemplo `[13]`) para sumar la hoja de turnos al Excel.
3. Ejecutar `python -m forecast_demanda.pipeline --config configs/mi_comercio.yaml`.

---

## Estructura

```
├── app.py                   # app web (Streamlit)
├── configs/                 # un YAML por comercio
├── datos_demo/              # demos ya agregadas por hora y un CSV de ejemplo
├── src/forecast_demanda/
│   ├── adaptadores/         # uci.py, csv_generico.py
│   ├── esquema.py           # formato estándar de entrada
│   ├── calendario.py        # horario, feriados, días cerrados
│   ├── fechas_especiales.py # feriados y fechas comerciales como variables
│   ├── eventos.py           # eventos del usuario: efecto medido o ajuste manual
│   ├── productos.py         # qué se vende y cuándo: rankings, familias, pares
│   ├── datos.py             # serie por hora
│   ├── features.py          # calendario y rezagos
│   ├── modelos.py           # baselines y gradient boosting por cuantiles
│   ├── evaluacion.py        # backtesting y métricas
│   ├── calibracion.py       # corrección conformal del P80 y el P90
│   ├── resumen.py           # frases en lenguaje simple
│   ├── dotacion.py          # capacidad, Erlang C, costo de equivocarse
│   ├── pronostico.py        # entrenar y pronosticar
│   ├── reportes.py          # CSV y Excel
│   ├── graficos.py
│   ├── pipeline.py          # todo con un comando
│   └── cli.py
├── notebooks/               # 01 exploración, 02 modelos, 03 dotación, 04 validación
├── outputs/                 # CSV, Excel y métricas
├── reports/figures/
└── tests/
```

## Próximos pasos

- **Conectar con Relevo**, mi planificador de turnos (Django, React y OR-Tools), que leerá `dotacion_sugerida.csv` como dotación requerida por franja.
- **Probarlo con datos de un comercio físico local**, con feriados de Uruguay y la capacidad por persona medida en la operación.
- Sumar variables externas, como el clima o las promociones, si el comercio las registra.
