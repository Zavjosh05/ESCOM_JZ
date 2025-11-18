from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk
#nltk.download('punkt')
import random

texto ="""
El gato duerme en la cama.
El perro ladra en el jardín.
La mujer alimenta al gato y al perro.
El gato y el perro son amigos.
"""

texto2="El sol se escondía lentamente detrás de las montañas cuando el viajero llegó al pequeño pueblo. Las casas, construidas con piedra y madera, reflejaban la luz dorada del atardecer. En la plaza central, los niños jugaban mientras los ancianos conversaban bajo los árboles. El viajero se detuvo frente a una fuente antigua y observó su reflejo en el agua tranquila. Había recorrido muchos caminos, cruzado ríos y desiertos, pero aún no había encontrado lo que buscaba. Llevaba un mapa gastado y una brújula que apenas funcionaba. Una mujer se acercó con una sonrisa amable y le ofreció un poco de pan. Él agradeció el gesto y le preguntó por el camino hacia el norte. La mujer señaló la carretera que cruzaba el valle y desaparecía entre las colinas. El viajero respiró profundamente y siguió su marcha. A medida que avanzaba, la noche cubría el cielo con un manto de estrellas. Cada paso lo acercaba a su destino, aunque todavía no sabía cuál era. El viento soplaba suave, trayendo consigo el aroma del bosque y el murmullo de los insectos. En ese silencio, comprendió que el viaje era más importante que la llegada."

import re
texto_limpio = re.sub(r'[^\wáéíóúñ\s]','',texto2.lower())
tokens = word_tokenize(texto_limpio)
oraciones = [tokens[i:i+6] for i in range (0, len(tokens),6)] #Agrupa en oraciones cortas

#print(oraciones)

modelo = Word2Vec(
    sentences = oraciones,
    vector_size=100,     #Dimensiones del vector
    window=3,           #Tamaño del contexto
    sg=1,               #Usa Skip-gram (0 = CBOW)
    min_count = 1,      #Incluye todas las palabras
    epochs = 300         #Número de iteraciones de entrenamiento
)

#print(modelo)

#print(modelo.wv['gato'])
#print(modelo.wv.most_similar('gato', topn=5))
#print(modelo.wv.similarity('gato', 'perro'))
#print(modelo.wv.similarity('gato', 'cama'))

def generar_texto_skipgram(modelo, palabra_inicial, longitud):
    texto=[palabra_inicial]
    palabra_actual = palabra_inicial

    for _ in range(longitud):
        try:
            candidatos = modelo.wv.most_similar(palabra_actual, topn=5)
            siguiente = random.choices([w for w, p in candidatos],
                                       weights=[p for w, p in candidatos],k=1)[0]
            texto.append(siguiente)
            palabra_actual = siguiente
        except KeyError:
            break
    return " ".join(texto)

#print(generar_texto_skipgram(modelo,'el', 15))

def predecir_contexto(palabra, oraciones):
    modelo = Word2Vec(
        sentences = oraciones,
        vector_size=100,     #Dimensiones del vector
        window=3,           #Tamaño del contexto
        sg=1,               #Usa Skip-gram (0 = CBOW)
        min_count = 1,      #Incluye todas las palabras
        epochs = 300         #Número de iteraciones de entrenamiento
    )
    palabras = []
    for mayor in modelo.wv.most_similar(palabra, topn=5):
        palabras.append(mayor[0])
    print(palabras)
    #for vez in palabras:
        #print(generar_texto_skipgram(modelo,vez,10))
    #print(generar_texto_skipgram(modelo,palabra,10))

predecir_contexto('viajero',oraciones)