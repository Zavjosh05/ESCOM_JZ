import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict, Counter
import gensim


text1 = """La inteligencia artificial está transformando la manera en que las empresas analizan grandes
volúmenes de datos.
Los modelos de aprendizaje automático permiten detectar patrones que antes pasaban
desapercibidos y mejorar la toma de decisiones.
"""

text2 = """En el ámbito de la salud, los sistemas basados en datos ayudan a predecir enfermedades y
optimizar tratamientos.
La calidad de los datos y la correcta interpretación de los modelos son factores críticos para
evitar diagnósticos erróneos.
"""

text3 = """Las técnicas de procesamiento de lenguaje natural permiten a las máquinas comprender
textos, responder preguntas y generar resúmenes automáticos.
El uso adecuado de corpus de entrenamiento es esencial para obtener resultados confiables.
"""

text4 = """Los algoritmos de recomendación utilizan el historial de comportamiento de los usuarios para
sugerir productos, noticias o contenido personalizado.
Un mal diseño del modelo puede introducir sesgos y afectar negativamente la experiencia del
usuario.
"""

#Realiza lo siguiente:
# • Trabaja con el corpus proporcionado (4 documentos).
# • Usa Python 3 y las bibliotecas: spaCy, scikit-learn, gensim.
# • Comenta tu código y entrega tanto el .py.

# Parte 1 – Preprocesamiento y lematización (20 puntos)
# • Carga los 4 documentos en una lista de Python.
# • Usando spaCy en español (es_core_news_sm):
# • Convierte cada documento a minúsculas.
# • Elimina signos de puntuación (incluyendo saltos de línea).
# • Lematiza las palabras.
# • Elimina stopwords en español.
# • Muestra la lista de tokens lematizados para cada documento.

# Cargar el modelo de spaCy para español
nlp = spacy.load("es_core_news_sm")
# Lista de documentos
documents = [text1, text2, text3, text4]

def preprocess_and_lemmatize(docs):
    lemmatized_docs = []
    for doc in docs:
        # Procesar el documento con spaCy
        spacy_doc = nlp(doc.lower())  # Convertir a minúsculas
        lemmatized_tokens = []
        for token in spacy_doc:
            # Eliminar signos de puntuación y stopwords, y lematizar
            if not token.is_punct and not token.is_space and not token.is_stop:
                lemmatized_tokens.append(token.lemma_)
        lemmatized_docs.append(lemmatized_tokens)
    return lemmatized_docs

print("Resultado de la primera parte:\n")
textos_lematizados = preprocess_and_lemmatize(documents)
print("Primer texto:\n",textos_lematizados[0],"\n\nSegundo texto:\n",textos_lematizados[1],
      "\n\nTercer texto:\n",textos_lematizados[2],"\n\nCuarto texto:\n",textos_lematizados[3])

# Parte 2 – Cálculo de TF-IDF (25 puntos)
# • Une los documentos normalizados (como texto lematizado unido por espacios).
# • Utiliza TfidfVectorizer de scikit-learn para obtener la matriz TF-IDF.
# • Para cada documento:
# • Muestra las 5 palabras con mayor valor TF-IDF.

def tf_idf(docs):
    # Unir los tokens lematizados en cadenas de texto
    joined_docs = [' '.join(doc) for doc in docs]
    # Crear el vectorizador TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(joined_docs)
    feature_names = vectorizer.get_feature_names_out()
    #imprimir las matrices
    print("\nMatriz TF-IDF:\n", tfidf_matrix.toarray())
    print("\nNombres de las características (palabras):\n", feature_names)
    
    # Mostrar las 5 palabras con mayor valor TF-IDF para cada documento
    for i, doc in enumerate(joined_docs):
        print(f"\nDocumento {i+1}:")
        tfidf_scores = tfidf_matrix[i].toarray()[0]
        top_indices = tfidf_scores.argsort()[-5:][::-1]
        for index in top_indices:
            print(f"Palabra: {feature_names[index]}, TF-IDF: {tfidf_scores[index]:.4f}")

tf_idf(textos_lematizados)

# Parte 3 – Predicción de texto con bigramas (25 puntos)
# A partir de los tokens lematizados de todos los documentos, construye un modelo de
# bigramas:
# • Cuenta las frecuencias de cada bigrama .
# • Para cada palabra calcula la probabilidad condicional:

# • Implementa una función predecir_siguiente(palabra, n=5) que devuelva las n palabras más
# probables que pueden seguir a palabra.
# • Usa tu función para predecir las palabras siguientes a:
# • "modelo"
# • "dato"
# • "usuario"
# • Implementa una función generar_texto_bigramas(palabra_inicial, longitud) que genere una
# secuencia de palabras usando siempre la palabra más probable siguiente. Genera al menos
# 2 textos diferentes empezando con palabras distintas.

def build_bigram_model(docs):
    bigram_freq = defaultdict(Counter)
    for doc in docs:
        for i in range(len(doc) - 1):
            bigram_freq[doc[i]][doc[i + 1]] += 1
    return bigram_freq

def predict_next_word(bigram_model, word, n=5):
    if word in bigram_model:
        most_common = bigram_model[word].most_common(n)
        return [w for w, _ in most_common]
    else:
        return []
    
bigram_model = build_bigram_model(textos_lematizados)
print("\nBigram Model:\n", dict(bigram_model))
print("\nPredicciones de palabras siguientes:")
print("Siguientes a 'modelo':", predict_next_word(bigram_model, "modelo"))
print("Siguientes a 'dato':", predict_next_word(bigram_model, "dato"))
print("Siguientes a 'usuario':", predict_next_word(bigram_model, "usuario"))

def generate_text_bigram(bigram_model, start_word, length):
    current_word = start_word
    result = [current_word]
    for _ in range(length - 1):
        next_words = bigram_model.get(current_word)
        if not next_words:
            break
        next_word = next_words.most_common(1)[0][0]
        result.append(next_word)
        current_word = next_word
    return ' '.join(result)

print("\nGeneración de texto con bigramas:")
print("Texto 1:", generate_text_bigram(bigram_model, "inteligencia", 10))
print("Texto 2:", generate_text_bigram(bigram_model, "sistema", 10))

# Parte 4 – Entrenamiento de un modelo CBOW (Word2Vec) (30 puntos)
# • Usa las oraciones lematizadas como sentences para entrenar un modelo Word2Vec de tipo
# CBOW (sg=0) con:
# • vector_size = 100
# • window = 5
# • min_count = 1
# • epochs = 50
# • Obtén y muestra los 5 vecinos más similares (con most_similar) para las palabras:
# • "modelo"
# • "dato"
# • "usuario"

def train_word2vec_model(docs):
    model = gensim.models.Word2Vec(
        sentences=docs,
        vector_size=100,
        window=5,
        min_count=1,
        sg=0,
        epochs=50
    )
    return model
word2vec_model = train_word2vec_model(textos_lematizados)
print("\nVecinos más similares:\n")
print("Similares a 'modelo':", word2vec_model.wv.most_similar("modelo", topn=5))
print("Similares a 'dato':", word2vec_model.wv.most_similar("dato", topn=5))
print("Similares a 'usuario':", word2vec_model.wv.most_similar("usuario", topn=5))
