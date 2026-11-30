# TP3 - Análisis de sentimiento en tweets

El objetivo es clasificar tweets como negativos, neutrales o positivos y comparar cuatro alternativas: dos modelos vistos en clase (BoW + Naive Bayes y TF-IDF + Regresión Logística), un modelo preentrenado (TextBlob) y un LLM (Groq).

Se usaron los dos archivos del dataset de la consigna: uno de entrenamiento con 1.600.000 tweets y uno de test con 498.

## Cómo reproducirlo

1. Clonar el repositorio.
2. Instalar las librerías y el modelo de spaCy en inglés:
   ```
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
3. Descargar el archivo de entrenamiento (ver `data/raw/README.md`) y ponerlo en `data/raw`. Solo hace falta para los notebooks 01, 02 y 03; del 04 en adelante se usan los datos ya procesados.
4. Ejecutar los notebooks en orden, del 01 al 07.
5. El notebook 06 pide una clave de Groq (gratuita, en console.groq.com). Se escribe en un cuadro al ejecutar la celda y no queda guardada. Las respuestas del LLM ya están guardadas en `data/processed`, así que no hace falta volver a correrlo para ver la comparación.

## Estructura

```
data/
  raw/          testdata.manual.2009.06.14.csv (el de training se descarga aparte)
  processed/    train_limpio, valid_limpio, test_final_limpio, predicciones_textblob_llm
  external/     (vacía)
models/         vectorizadores, modelos y márgenes (.joblib)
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

**Discovery.** Los archivos no traen nombres de columnas y hay que leerlos con encoding latin-1. Lo más importante: el de entrenamiento solo tiene negativos y positivos (800.000 de cada uno), sin neutrales, mientras que el de test tiene las tres clases. También encontré 1.685 tweets repetidos con la misma información pero etiquetados una vez como negativos y otra como positivos, y que el archivo viene ordenado por polaridad.

**EDA.** Negativos y positivos tienen casi el mismo largo, y en test los neutrales son más cortos. Los neutrales son sobre todo tweets informativos con links o nombres de marcas. Casi la mitad de los tweets tiene menciones con @ y hay ruido de HTML como &amp;. Las palabras de negación (not, no, never) están en la lista de stopwords, así que decidí conservarlas para no perder el sentido de frases como "not good".

**Preprocesamiento.** Saqué los tweets con etiquetas contradictorias y los textos repetidos. Tomé una muestra balanceada de 100.000 tweets de entrenamiento, porque limpiar 1,6 millones con spaCy tardaría horas. Limpié el texto (menciones, links, símbolos, stopwords menos negaciones, lemas con spaCy). El test lo dividí en dos mitades: validación para elegir el umbral de los neutrales y test final para comparar.

**Modelos.** Usé BoW con Naive Bayes y TF-IDF con Regresión Logística, con palabras y pares de palabras (n-gramas) para captar cosas como "not good". Con solo negativos y positivos, los dos llegan a 0,83 de accuracy en validación, sin overfitting.

**Neutrales.** Como el entrenamiento no tiene neutrales, marqué como neutral los tweets donde el modelo duda, es decir, cuando la probabilidad de positivo queda cerca de 0,5. El margen lo elegí con validación: 0,20 para Regresión Logística y 0,30 para Naive Bayes.

**TextBlob y LLM.** A TextBlob le pasé el texto original. Para el LLM usé el modelo openai/gpt-oss-20b de Groq, con un prompt que pide responder una sola palabra (negative, neutral o positive) y temperature=0. La respuesta se convierte a -1, 0 o 1.

**Comparación (test final, 249 tweets, 3 clases):**

| Alternativa | Accuracy | F1 macro |
|---|---|---|
| BoW + Naive Bayes | 0.55 | 0.56 |
| TF-IDF + Regresión Logística | 0.59 | 0.59 |
| TextBlob | 0.66 | 0.66 |
| LLM (Groq) | 0.85 | 0.84 |

Usé F1 macro como métrica principal porque le da el mismo peso a las tres clases, así que un modelo no puede verse bien ignorando a los neutrales.

## Conclusiones

- El LLM fue la mejor alternativa por lejos. Entiende el tono, los sentimientos mezclados y las quejas sin palabras negativas, que los otros modelos no captan. Su desventaja es que depende de un servicio externo y tarda mucho más.
- TextBlob, sin entrenar nada, superó a los modelos entrenados, pero confunde tweets negativos que tienen palabras positivas.
- Los modelos entrenados separan bien negativos de positivos, pero el entrenamiento no tiene neutrales, y el margen de duda manda a neutral muchos tweets que sí tenían sentimiento.
- Limitaciones: el test es chico, y sus etiquetas miden el sentimiento hacia la marca de la query, no siempre el del tweet completo. Por ejemplo, "the day I never have to deal with Comcast again will be one of the best days of my life" está etiquetado como negativo.