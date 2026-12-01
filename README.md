# Intención de abandono La Paz ACA 2

Autor: Jhonathan Holguin Rivera. Especialización en Analítica de Datos, CUN.

## Objetivo
Examinar asociaciones de las dimensiones de intención de abandono y comparar internamente modelos que estiman sus cinco niveles. No se observa abandono efectivo ni existe seguimiento de matrícula.

## Datos y reproducción
Fuente Correa (2026), Mendeley Data V2: https://doi.org/10.17632/kxgrpy8sfp.2, licencia CC BY 4.0. El ZIP no se redistribuye. Descargarlo y colocarlo sin descomprimir en data/raw/. La huella verificada consta en source_manifest.json. Si difiere, detenerse y revisar versión o reempaquetado; no sustituir el hash sin documentar el motivo.

Instalar `python -m pip install -r requirements.txt` y ejecutar `python ejecutar_aca2.py` desde la raíz. Alternativa: abrir notebooks/ACA2_Holguin_Rivera.ipynb en Colab y seguir sus celdas. La preparación histórica se puede regenerar con ejecutar_aca1.py; sus microdatos resultantes son locales.

## Diseño
M0, M1 y M2 por dimensión, convergencia, VIF completo y diagnóstico de pendientes comunes entre cuatro umbrales mediante Wald sandwich por participante. Predictores académicos modelados por punto. Comparación auxiliar de nueve clasificadores con prueba estratificada 20 %, validación anidada externa 5 × 2, interna de tres pliegues y cuatro configuraciones por modelo entrenable. La referencia fija está exenta. Semilla 20261024. Selección de variables, escalado e ingeniería dentro de Pipeline. Mejor modelo elegido por CV, no por prueba. Dos variables creadas: diferencia de satisfacción y oportunidades, e interacción de primera generación y arriendo. La ablación retira conjuntamente ingeniería y selección.

## Resultados y límites
results/tables contiene resultados agregados, métricas por partición, espacios y mejores parámetros, advertencias y ablación. results/experiments.csv registra cada ajuste final del procedimiento o corrida de evaluación; cada búsqueda representa sus ajustes internos y no una fila por cada combinación candidata. La muestra completa fue explorada en ACA1: la prueba es interna, no externa. Las métricas son modestas; no permiten proponer alertas individuales. M1 académico mostró señal nominal de heterogeneidad entre umbrales. Las advertencias de convergencia de L1 y MLP se mantienen visibles. El AIC de modelos ordinales no se compara con el F1 de clasificadores.

## Entorno
Ver results/environment_aca2.json y requirements.txt. Los resultados se generaron en CPU en el entorno registrado. Los tiempos corresponden a búsqueda y ajuste completos por pliegue; la duración de cada candidato no se registra separadamente. No se acredita una ejecución en Colab por incluir este archivo: el autor debe ejecutarlo y revisar las salidas. El cuaderno se entrega sin salidas individuales ni microdatos.

## Licencias y citas
Datos Correa (2026), Mendeley Data, versión 2, https://doi.org/10.17632/kxgrpy8sfp.2, CC BY 4.0. Código propio MIT. Consultar DATA_LICENSE.md. Documentación de modelos: https://www.statsmodels.org/stable/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html y https://scikit-learn.org/stable/common_pitfalls.html.

## Publicación
Paquete preparado para v0.2. Su creación no implica que la etiqueta ya se haya publicado. Seguir GUIA_ACTUALIZACION.md y retirar los microdatos de la rama y revisar versiones históricas antes de compartir.
