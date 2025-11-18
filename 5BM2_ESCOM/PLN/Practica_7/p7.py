from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
import re
import random
#nltk.download('punkt')

texto = """
El gato duerme en la cama.
El perro ladra en el jardín.
La mujer alimenta al gato y al perro.
El gato y el perro son amigos.
"""

texto_limipio = re.sub(r'[^\wáéíóúñ\s]', '', texto.lower())
tokens = word_tokenize(texto_limipio, language='spanish')
oraciones = [tokens[i:i+6] for i in range (0,len(tokens), 6)] #agrupa en oraciones cortas

print(oraciones)

modelo = Word2Vec(
    sentences=oraciones,
    vector_size=50, #dimensiones del vector
    window=2, #tamaño del contexto
    sg=1, # usa Skip-Gram (0 = CBOW)
    min_count=1, #incluye todas las palabras
    epochs=300 #número de iteraciones de entrenamiento
)

print("\nvector de la palabra gato:\n",modelo.wv['gato'])
print("\ntop 10 palabras relacionadas con 'gatos':\n",modelo.wv.most_similar('gato',topn=10))

print("\nsimilaridad entre palabras:\ngato-perro",
      modelo.wv.similarity('gato','perro'),"\ngato-cama",modelo.wv.similarity('gato','cama'))

def generar_texto_skipgram(modelo, palabra_inicial,longitud=15):
    texto = [palabra_inicial]
    palabra_actual = palabra_inicial

    for _ in range(longitud):
        try:
            candidatos = modelo.wv.most_similar(palabra_actual, topn=5)
            siguiente = random.choices([w for w, p in candidatos],
                                       weights=[p for w, p in candidatos], k=1)[0]
            texto.append(siguiente)
            palabra_actual = siguiente
        except KeyError:
            break
    return " ".join(texto)

print("\nTexto generado a partir de 'gato':")
print(generar_texto_skipgram(modelo, 'gato', longitud=10))

# Ejercicio:
# Entrena el modelo con window=3 y vector_size=100
# Implementa una función predecir_contexto(palabra,topn=5) que:
# -Devuelva las 5 palabras más similares.
# -Imprima una oración generada automáticamente con ellas.

text = """El sol se escondía lentamente detrás de las montañas cuando el viajero llegó al pequeño pueblo.
Las casas, construidas con piedra y madera, reflejaban la luz dorada del atardecer.
En la plaza central, los niños jugaban mientras los ancianos conversaban bajo los árboles.
El viajero se detuvo frente a una fuente antigua y observó su reflejo en el agua tranquila.
Había recorrido muchos caminos, cruzado ríos y desiertos, pero aún no había encontrado lo que buscaba.
Llevaba un mapa gastado y una brújula que apenas funcionaba.
Una mujer se acercó con una sonrisa amable y le ofreció un poco de pan.
Él agradeció el gesto y le preguntó por el camino hacia el norte.
La mujer señaló la carretera que cruzaba el valle y desaparecía entre las colinas.
El viajero respiró profundamente y siguió su marcha.
A medida que avanzaba, la noche cubría el cielo con un manto de estrellas.
Cada paso lo acercaba a su destino, aunque todavía no sabía cuál era.
El viento soplaba suave, trayendo consigo el aroma del bosque y el murmullo de los insectos.
En ese silencio, comprendió que el viaje era más importante que la llegada."""

import unicodedata
from nltk import bigrams, FreqDist
text = re.sub(r'[^\wáéíóúñ\s]', '', text.lower())
tokens = word_tokenize(text, language='spanish')
oraciones = [tokens[i:i+10] for i in range(0, len(tokens), 10)]
modelo2 = Word2Vec(
    sentences=oraciones,
    vector_size=100,
    window=3,
    sg=1,
    min_count=1,
    epochs=300
)
def predecir_contexto(palabra, modelo, topn=5):
    try:
        oracion = []
        similares = modelo.wv.most_similar(palabra, topn=topn)
        print(f"Palabras más similares a '{palabra}':")
        for palabra_similar, similitud in similares:
            print(f"{palabra_similar}: {similitud:.4f}")
            oracion.append(palabra_similar)
        
        print("\nOración generada con las palabras más similares:\n",oracion)

        
    except KeyError:
        print(f"La palabra '{palabra}' no está en el vocabulario del modelo.")

print("\n\n")
predecir_contexto("viajero",modelo2, topn=5)