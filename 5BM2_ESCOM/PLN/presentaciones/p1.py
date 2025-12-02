import spacy

# Cargar modelo en español con POS, NER y dependencias
nlp = spacy.load("es_core_news_md")

texto = """
El científico mexicano Luis Roberto Sánchez presentó un nuevo modelo de análisis de datos
en la Universidad Nacional Autónoma de México durante la conferencia internacional DataFuture 2025.
El evento reunió a expertos de IBM, Google y otras organizaciones líderes del sector tecnológico.
"""

doc = nlp(texto)

#POS TAGGING
print("===POS TAGGING===")
for token in doc:
    print(f"{token.text:<15} {token.pos_:<10} {token.tag_:<10} ")

# CHUNKING (Frases nominales)
print("\n===CHUNKING (Frases nominales) ===")
for chunk in doc.noun_chunks:
    print(chunk.text)

# NAMED ENTITY RECOGNITION
print("\n===NAMED ENTITY===")
for ent in doc.ents:
    print(f"{ent.text:<40} {ent.label_}")