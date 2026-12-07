# Datos de las demos

Ventas agregadas por hora (tickets únicos y unidades), generadas con
`python scripts/preparar_demos.py` a partir de:

- `demo_uci_por_hora.csv`: *Online Retail II*, UCI Machine Learning Repository
  (Chen, D., 2012). Licencia CC BY 4.0.
  https://archive.ics.uci.edu/dataset/502/online+retail+ii
- `panaderia_edimburgo_por_hora.csv`: *The Bread Basket*, OpenML (id 43422).
  Licencia CC0. https://www.openml.org/d/43422
- `ventas_ejemplo.csv`: los mismos tickets de la panadería, en el formato típico
  de una exportación de caja (punto y coma, fecha y hora separadas, una fila
  por producto vendido). Sirve para probar la opción "Subir mis ventas" de la app.
- `demo_uci_productos.parquet`: Online Retail II por producto, reducido para la
  pestaña "Qué se vende y cuándo": el último año (diciembre 2010 a diciembre 2011),
  los 300 productos con más importe y sin cancelaciones. Se genera con
  `python scripts/preparar_demo_productos.py`.
