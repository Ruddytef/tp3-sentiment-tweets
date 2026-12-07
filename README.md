# TP3 - Análisis de sentimiento en tweets

El objetivo es clasificar tweets según su sentimiento y comparar cuatro alternativas: dos modelos vistos en clase (BoW + Naive Bayes y TF-IDF + Regresión Logística), un modelo preentrenado (TextBlob) y un LLM (DeepSeek).

Se usaron los dos archivos del dataset de la consigna: uno de entrenamiento con 1.600.000 tweets (solo negativos y positivos) y un test manual con 498 tweets (negativos, neutrales y positivos). Todas las alternativas se evaluaron sobre el dataset completo, no sobre una muestra.

## Cómo reproducirlo

1. Clonar el repositorio.
2. Instalar las librerías y el modelo de spaCy en inglés:
   ```
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
3. Descargar el archivo de entrenamiento (ver `data/raw/README.md`) y ponerlo en `data/raw`.
4. Ejecutar los notebooks en orden, del 01 al 07. El 03 genera `train_limpio.csv`, que no está en el repositorio porque pesa demasiado.
5. El notebook 06 pide una clave de DeepSeek (platform.deepseek.com). Se escribe en un cuadro al ejecutar la celda y no queda guardada. Las respuestas del LLM para todo el dataset ya están en `data/processed/llm_partes`, así que esa celda las reutiliza y no vuelve a consultar.

## Estructura

```
data/
  raw/          testdata.manual.2009.06.14.csv (el de training se descarga aparte)
  processed/    test manual limpio, predicciones del test manual y respuestas del LLM (llm_partes)
  external/     (vacía)
models/         vectorizadores y modelos entrenados con todo train (.joblib)
notebooks/
  01_lectura_y_discovery.ipynb
  02_eda.ipynb
  03_preprocesamiento.ipynb
  04_modelos.ipynb
  05_umbral_neutral.ipynb
  06_textblob_y_llm.ipynb
  07_comparacion.ipynb
requirements.txt
```

## Lo que fui haciendo

**Discovery.** Los archivos no traen nombres de columnas y hay que leerlos con encoding latin-1. El de entrenamiento solo tiene negativos y positivos (800.000 de cada uno), sin neutrales, mientras que el test tiene las tres clases. Encontré 1.685 tweets repetidos etiquetados una vez como negativos y otra como positivos, y que el archivo viene ordenado por polaridad.

**EDA.** Negativos y positivos tienen casi el mismo largo. Las negaciones aparecen en el 29,6% de los negativos y en el 13,6% de los positivos, y como están en la lista de stopwords decidí conservarlas. Los positivos tienen más menciones, links y signos de exclamación. Muchas de las palabras más polarizadas son hashtags, spam o noticias de esos días. Al mirar el sentimiento por día de la semana, el fin de semana parece más positivo (53,6% contra 45,3%), pero hay franjas de miércoles y jueves con 0% de positivos: la diferencia viene de cómo se recolectaron los tweets, no del ánimo de la gente. Por eso no uso la fecha ni la hora como variables.

**Preprocesamiento.** Saqué los tweets con etiquetas contradictorias y los textos repetidos, y quedaron 1.579.794. Limpié el texto (menciones, links, símbolos, stopwords menos negaciones, lemas con spaCy) y borré los que quedaron vacíos: 1.569.368 tweets. Dividí train en dos mitades estratificadas, A y B, y el test manual también.

**Modelos.** BoW con Naive Bayes y TF-IDF con Regresión Logística, con palabras y pares de palabras (n-gramas). Entrené con la mitad A y evalué con la B, y después al revés. Así cada tweet se predice con un modelo que no lo vio, y la evaluación usa los 1,57 millones de tweets.

**Neutrales.** Como train no tiene neutrales, marco como neutral los tweets donde el modelo duda (probabilidad de positivo cerca de 0,5). El margen lo elijo con una mitad del test manual y lo evalúo con la otra, y al revés.

**TextBlob y LLM.** A TextBlob le pasé el texto original. Para el LLM usé DeepSeek (deepseek-flash), porque el plan gratis de Groq permite unas 1.000 consultas por día y no alcanza para 1,57 millones de tweets. Mando 20 tweets por consulta, con temperature=0 y sin modo de razonamiento. Clasificar todo tardó 25 minutos.

## Resultados

**Todo el dataset (1.569.368 tweets, negativo y positivo):**

| Alternativa | Accuracy | F1 macro |
|---|---|---|
| BoW + Naive Bayes | 0,773 | 0,773 |
| TF-IDF + Regresión Logística | 0,789 | 0,789 |
| TextBlob | 0,442 | 0,525 |
| LLM (DeepSeek) | 0,809 | 0,809 |

Las mitades A y B dan casi lo mismo (diferencias de 0,001), así que el resultado es estable.

**Test manual (498 tweets, 3 clases):**

| Alternativa | Accuracy | F1 macro | F1 neutral |
|---|---|---|---|
| BoW + Naive Bayes | 0,614 | 0,606 | 0,448 |
| TF-IDF + Regresión Logística | 0,641 | 0,628 | 0,459 |
| TextBlob | 0,651 | 0,645 | 0,639 |
| LLM (DeepSeek) | 0,888 | 0,885 | 0,842 |

Usé F1 macro como métrica principal porque le da el mismo peso a cada clase, así que un modelo no puede verse bien ignorando una.

## Conclusiones

- El LLM fue la mejor alternativa en las dos evaluaciones. Entiende el contexto, la ironía, los sentimientos mezclados y otros idiomas. Su desventaja es que depende de un servicio externo, necesita internet y una clave, y tarda minutos donde los otros tardan segundos.
- En el dataset grande, Regresión Logística queda a solo 2 puntos del LLM. Para separar negativo de positivo, un modelo simple funciona casi igual de bien.
- Con neutrales la diferencia es grande: los modelos entrenados mandan casi la mitad de los neutrales a positivo, porque nunca vieron neutrales al entrenar.
- TextBlob no encuentra sentimiento en el 35% de los tweets y reconoce mal los negativos.
- Limitaciones: las etiquetas del dataset grande se pusieron automáticamente según el emoticón del tweet y tienen errores (por ejemplo, "omg ill kill you if you do" figura como positivo). En el 8,9% de los tweets fallan todos los modelos. El test manual, el único con neutrales, tiene solo 498 tweets.
