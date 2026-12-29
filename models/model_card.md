# Ficha del modelo final

Autor: Jhonathan Holguin Rivera. Línea: Inteligencia Artificial.

## Propósito y versiones
Análisis académico de intención declarada en tres dominios. Modelos complementarios congelados desde ACA 2: árbol para personal, regresión logística para socioeconómica y académica. M1/M2 ordinales son el componente asociativo principal. El paquete está preparado para v1.0; no acredita publicación remota.

## Datos y población
333 respuestas voluntarias de una encuesta pública de 2025 de la Universidad Nacional de Colombia, sede de La Paz. Fuente Correa (2026), Mendeley Data, versión 2. No se ha aplicado una nueva encuesta. No hay seguimiento de matrícula. Fuente y licencia en source_manifest.json y DATA_LICENSE.md.

## Entradas y salida
Cuatro puntuaciones académicas y tres indicadores de primera generación, arriendo y ayuda. Dos términos creados dentro de la tubería. La selección de siete de nueve columnas y la escala se ajustan dentro de cada pliegue. Las tres respuestas se recodifican con 6-x a niveles 1 a 5. SHAP explica únicamente la suma P(nivel 4 o 5).

## Entrenamiento y evaluación
Semilla 20261024. Reserva interna 20 % (67 por dominio) y desarrollo 266. CV externa 5x2 e interna 3, búsqueda de cuatro configuraciones. Exploración de todos los registros en ACA 1 anterior a la reserva: no validación externa. No se vuelve a escoger el modelo a partir de la prueba. Comparaciones con 36 pares por dimensión y Holm; dependencia de pliegues reconocida. Bootstrap de prueba con modelo fijo y 10 000 remuestras. Bootstrap ordinal de 1000 intentos por especificación y dimensión.

## Métricas
```csv
dimension,modelo,f1_macro,ic95_inf,ic95_sup,B,metodo
personal,Arbol,0.1871345029239766,0.1028453585283342,0.2696339352454792,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
personal,Ingenuo,0.1022222222222222,0.0771084337349397,0.1265306122448979,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
personal,Diferencia,0.0849122807017543,-0.000113018832113,0.1701834623395553,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
socioeconomica,Logistica,0.1742450142450142,0.1094735845295055,0.2410568944355022,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
socioeconomica,Ingenuo,0.098876404494382,0.073170731707317,0.1237113402061855,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
socioeconomica,Diferencia,0.0753686097506322,0.0124177342182435,0.1412448149554843,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
academica,Logistica,0.1900928792569659,0.1355527009222661,0.2385455670766015,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
academica,Ingenuo,0.1118279569892473,0.0847058823529411,0.1346534653465346,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
academica,Diferencia,0.0782649222677186,0.0240553110659822,0.1273893670966048,10000,percentil por personas en prueba interna; modelo fijo; cinco etiquetas fijas
```

## Uso previsto y límites
Investigación, enseñanza y discusión contextual. No usar para negar apoyos, priorizar individuos, etiquetar abandono, decisiones clínicas, sanciones o conclusiones causales. El desempeño es modesto y la sensibilidad de los niveles altos es insuficiente. Las probabilidades no se han calibrado ni validado prospectivamente. No se presentan como riesgos de abandono efectivo.

## Equidad y privacidad
Los indicadores binarios simplifican condiciones sociales. No hay auditoría suficiente para acreditar equidad, ni un estudio de impacto de uso. Evitar inferir irrelevancia social de una variable descartada. No se publican microdatos, índices, predicciones individuales ni modelos serializados. Las explicaciones de casos no incluyen identificadores ni perfiles de entrada completos. Revisar el historial del repositorio y etiquetas antiguas con el propietario.

## Mantenimiento
Una nueva cohorte, nuevas variables, recodificación o uso institucional requieren nuevo protocolo, revisión ética y nueva validación. Conservar v0.1 y v0.2 como historia metodológica, sin afirmar que su contenido ya fue purgado. Responsable de publicación y acceso: propietario de la cuenta GitHub.
