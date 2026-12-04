import csv
from pathlib import Path
from langchain_postgres import PGVector

from rag.embeddings import crear_embeddings
from rag.vectorstore import obtener_conexion
from rag.hybrid import buscar_hibrido
from rag.reranker import rerank
from rag.generator import generar_respuesta  # Tu función que llama al LLM
from tests.parse_preguntas import cargar_preguntas

RUTA_SALIDA = Path("resultados/respuestas_generadas.csv")

def main():
    preguntas = cargar_preguntas()
    RUTA_SALIDA.parent.mkdir(exist_ok=True)

    print("Iniciando generación de respuestas con el LLM (esto puede tardar)...")
    
    filas = []

    for p in preguntas:
        print(f"Generando respuesta para {p['id']}...")

        # 1. Recuperar contexto (usando tu motor mejorado)
        candidatos = buscar_hibrido(p["pregunta"], k_semantico=30, k_final=30)
        resultados_finales = rerank(p["pregunta"], candidatos, top_k=20)
        documentos_relevantes = [doc for doc, _ in resultados_finales]

        # 2. Generar respuesta con el LLM
        # Nota: Por defecto usarás Ollama. Si quieres usar OpenAI, cambia modelo="openai"
        try:
            respuesta_llm = generar_respuesta(
                p["pregunta"], 
                documentos_relevantes, 
                modelo="ollama" 
            )
        except Exception as e:
            respuesta_llm = f"ERROR: {str(e)}"

        # 3. Guardar los resultados
        filas.append({
            "ID": p["id"],
            "Nivel": p["nivel"],
            "Pregunta": p["pregunta"],
            "Respuesta_esperada": p["evidencia_raw"],
            "Respuesta_esperada": p["respuesta_esperada"], # (Aquí podríamos leer la col. H real)
            "Respuesta_LLM": respuesta_llm
        })

    # Guardar a CSV
    with RUTA_SALIDA.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "Nivel", "Pregunta", "Respuesta_esperada", "Respuesta_LLM"])
        writer.writeheader()
        writer.writerows(filas)

    print("\n" + "=" * 70)
    print(f"¡Listo! Respuestas guardadas en: {RUTA_SALIDA}")
    print("=" * 70)

if __name__ == "__main__":
    main()
