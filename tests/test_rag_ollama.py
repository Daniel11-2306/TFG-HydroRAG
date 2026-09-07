from rag.loader import cargar_documentos
from rag.splitter import dividir_documentos
from rag.vectorstore import crear_vectorstore
from rag.generator import generar_respuesta


print("========================================")
print("      PRUEBA RAG + OLLAMA")
print("========================================")


# 1. Cargar documentos
print("\n[1] Cargando documentos...")

documentos, numero_documentos = cargar_documentos()

print(f"Documentos PDF: {numero_documentos}")
print(f"Total de páginas cargadas: {len(documentos)}")


# 2. Dividir documentos
print("\n[2] Dividiendo documentos...")

chunks = dividir_documentos(documentos)

print(f"Chunks generados: {len(chunks)}")


# 3. Conectar con PostgreSQL + pgvector
print("\n[3] Conectando con PostgreSQL + pgvector...")

vectorstore = crear_vectorstore(chunks)

print("Vectorstore conectado correctamente")


# 4. Pregunta
pregunta = (
    "¿Cuál es el balance de aguas subterráneas "
    "del acuífero del Valle del Mezquital?"
)

print("\n[4] Pregunta:")
print(pregunta)


# 5. Recuperación
print("\n[5] Buscando información relevante...")

documentos_relevantes = vectorstore.similarity_search(
    pregunta,
    k=5
)

print(
    f"Documentos recuperados: "
    f"{len(documentos_relevantes)}"
)


# 6. Mostrar fuentes recuperadas
print("\n[6] Fuentes recuperadas:")

for i, documento in enumerate(documentos_relevantes, 1):

    print(f"\n--- Fuente {i} ---")

    print(
        documento.page_content[:500]
        .replace("\n", " ")
    )


# 7. Generar respuesta con Ollama
print("\n[7] Generando respuesta con Ollama...")

respuesta = generar_respuesta(
    pregunta,
    documentos_relevantes,
    modelo="ollama"
)


# 8. Mostrar respuesta
print("\n========================================")
print("              RESPUESTA")
print("========================================")

print(respuesta)

print("\n========================================")
print("          FIN DE LA PRUEBA")
print("========================================")
