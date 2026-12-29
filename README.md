# Intención de abandono, cierre ACA 3

Autor: Jhonathan Holguin Rivera. Director: Andrés Felipe Solís Pino. CUN, Especialización en Analítica de Datos. Línea de profundización: Inteligencia Artificial.

## Resultados y alcance
Análisis secundario de 333 respuestas de una encuesta pública de 2025. Intención declarada, no abandono observado ni efecto causal. Leer models/model_card.md antes de interpretar los clasificadores. El estudio no respalda priorización individual de servicios.

## Cómo reproducir
1. Descargar la versión 2 de la fuente indicada en source_manifest.json. Guardar el ZIP exacto como data/raw/student_retention_dataset_lapaz_2025.zip. No extraer ni reempaquetar.
2. Crear un entorno Python e instalar `pip install -r requirements.txt`.
3. Ejecutar `python ejecutar_aca3.py` desde esta carpeta y luego `python complementos_aca3.py` y `python protocolo_descriptivo.py`.
4. Ejecutar `python figuras_finales.py` para los paneles y el bosque de intervalos utilizados en el cierre.
5. Consultar results/tables y results/figures. Los índices y predicciones se escriben únicamente en private/, excluido de la distribución.

El ACA 3 usa las métricas originales conservadas en results_aca2/. Reajusta los tres modelos seleccionados y comprueba las matrices y treinta métricas del modelo completo antes de generar evidencia nueva. Para regenerar la batería histórica completa, usar requirements_aca2.txt y ejecutar ejecutar_aca2.py en una copia separada: esa ejecución no debe sobrescribir los resultados archivados sin revisar las versiones. Los resultados del ACA 1, diccionarios y figuras están en results_aca2/aca1 y se conservan sin microdatos.

## Tablas y figuras
Los nombres de los CSV son estables. El documento cita los archivos en las notas y el Anexo H. Las figuras nuevas se regeneran con los scripts del cierre. La tabla de ablación contiene completo y tres variantes para cada dominio. Los valores de dependencia SHAP se publican agregados. El directorio results_aca2 conserva el contexto de las figuras 1-14 y de los anexos del avance anterior.

## Entorno y tiempos
La ejecución adjunta utilizó CPU en un entorno Linux fuera de Colab, sin GPU. Python y versiones exactas en results/environment_aca3.json y requirements.txt. Los tiempos de la batería original están en results_aca2/tables/comparacion_modelos.csv y metricas_prueba.csv. Los reajustes del cierre están en results/tables/tiempos_reajuste.csv; el bootstrap ordinal, en bootstrap_ordinal_ejecucion.csv. El cuaderno registra su entorno al volver a ejecutarse: no se afirma que el cálculo adjunto ocurrió en la cuenta de Colab del autor.

## Comparaciones e incertidumbre
Friedman y Wilcoxon-Holm se interpretan como exploratorios por el solapamiento entre pliegues. Se añade t corregida por Nadeau y Bengio como sensibilidad. Los IC de F1 de prueba condicionan al modelo fijo y no incluyen su reentrenamiento. El bootstrap ordinal condiciona a la muestra disponible. Ausencia de rechazo no prueba igualdad ni valida un supuesto.

## Disponibilidad
GitHub: https://github.com/jhonathan0306/intencion-abandono-lapaz
Versión histórica ACA 2: https://github.com/jhonathan0306/intencion-abandono-lapaz/releases/tag/v0.2
Cuaderno del proyecto compartido por el autor: https://colab.research.google.com/drive/1lSzPzdC1d7GU5U86Pim7jQZJ0UWlmBqt?usp=sharing

El cuaderno nuevo se incluye en notebooks/ACA3_Holguin_Rivera.ipynb para ejecutar y publicar por el propietario. Crear v1.0 después de subir y revisar los archivos. No se declara despliegue ni DOI. El paquete local no acredita actualización remota.

## Licencias, citas y uso de IA
Datos: Correa, C. (2026), Mendeley Data, versión 2, https://doi.org/10.17632/kxgrpy8sfp.2, licencia CC BY 4.0. Código propio: MIT. Consultar DATA_LICENSE.md. SHAP: Lundberg y Lee (2017), https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html. Comparación corregida: documentación oficial de scikit-learn, https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html.

ChatGPT apoyó código, cálculos, comprobación y borradores. La redacción y revisión personal final y la sustentación corresponden al autor. La matriz verificacion_requisitos_32_propia.csv es una revisión propia de los requisitos disponibles: no se presenta como la lista institucional de 32 puntos, cuyo contenido no pudo consultarse.

Para el análisis histórico del ACA 1, el cuaderno sin salidas se conserva en notebooks/ACA1_Holguin_Rivera.ipynb. ejecutar_aca1.py ejecuta sus celdas de análisis en una copia de trabajo separada y omite la descarga interactiva de Colab. Las figuras del primer avance se conservan en results_aca2/aca1.
