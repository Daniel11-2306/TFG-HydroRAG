
from sqlalchemy import create_engine, text
from rag.vectorstore import crear_vectorstore, obtener_conexion

def main():
    pregunta = (
    "¿Qué tendencia muestra el potencial hidráulico y qué periodicidad "
    "tienen los ciclos identificados en Mérida?"
    )

    vectorstore = crear_vectorstore([])
    embeddings = vectorstore.embeddings
    vector_pregunta = embeddings.embed_query(pregunta)

    engine = create_engine(obtener_conexion())

    consulta = text("""
        SELECT id, document, cmetadata->>'source' AS source,
               cmetadata->>'page_label' AS page_label,
               embedding <=> CAST(:vector AS vector) AS distancia
        FROM langchain_pg_embedding
        WHERE collection_id = (
            SELECT uuid
            FROM langchain_pg_collection
            WHERE name = 'hydrorag_real'
        )
        AND cmetadata->>'source' IS NOT NULL
        ORDER BY embedding <=> CAST(:vector AS vector)
        LIMIT 15
    """)

    consulta_posicion = text("""
        SELECT posicion
        FROM (
            SELECT id,
                   ROW_NUMBER() OVER (
                       ORDER BY embedding <=> CAST(:vector AS vector)
                   ) AS posicion
            FROM langchain_pg_embedding
            WHERE collection_id = (
                SELECT uuid
                FROM langchain_pg_collection
                WHERE name = 'hydrorag_real'
            )
            AND cmetadata->>'source' IS NOT NULL
        ) AS ranking
        WHERE id = '266bf48a-06ae-472a-be35-42c17732bcf5'
    """)

    with engine.connect() as conn:
        resultados = conn.execute(
            consulta,
            {"vector": str(vector_pregunta)}
        ).fetchall()

        posicion = conn.execute(
            consulta_posicion,
            {"vector": str(vector_pregunta)}
        ).scalar_one_or_none()

    print("\n=== 15 FRAGMENTOS MÁS CERCANOS ===")
    for i, fila in enumerate(resultados, start=1):
        print(f"\n{i}. Distancia: {fila.distancia:.4f}")
        print(f"Página: {fila.page_label}")
        print(f"Fuente: {fila.source}")
        print(f"Texto: {fila.document[:350]}")

    print("\n=== POSICIÓN DEL FRAGMENTO OBJETIVO ===")
    if posicion is not None:
        print(f"Posición global: {posicion}")
    else:
        print("No se encontró el fragmento objetivo en la colección.")

    engine.dispose()

if __name__ == "__main__":
    main()
