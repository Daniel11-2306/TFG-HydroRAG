import os

from dotenv import load_dotenv
from langchain_postgres import PGVector

from rag.embeddings import crear_embeddings


load_dotenv()


COLLECTION_NAME = "hydrorag_chunk500"


def obtener_conexion():
    return (
        f"postgresql+psycopg://"
        f"{os.getenv('POSTGRES_USER', 'postgres')}:"
        f"{os.getenv('POSTGRES_PASSWORD')}"
        f"@{os.getenv('POSTGRES_HOST', 'localhost')}:"
        f"{os.getenv('POSTGRES_PORT', '5432')}/"
        f"{os.getenv('POSTGRES_DB', 'hydrorag')}"
    )

def obtener_fuentes_indexadas():
    """
    Obtiene las rutas de los PDFs que ya están indexados
    en la colección de PostgreSQL + pgvector.
    """

    from sqlalchemy import create_engine, text

    connection = obtener_conexion()
    engine = create_engine(connection)

    consulta = text(
        """
        SELECT DISTINCT cmetadata->>'source' AS source
        FROM langchain_pg_embedding
        WHERE collection_id = (
            SELECT uuid
            FROM langchain_pg_collection
            WHERE name = :collection_name
        )
        """
    )

    with engine.connect() as conn:
        resultados = conn.execute(
            consulta,
            {"collection_name": COLLECTION_NAME}
        )

        fuentes = {
            fila[0]
            for fila in resultados
            if fila[0]
        }

    engine.dispose()

    return fuentes

def obtener_documentos_nuevos(documentos):
    """
    Filtra los documentos cuyos PDFs todavía no están indexados.
    """

    fuentes_indexadas = obtener_fuentes_indexadas()

    documentos_nuevos = []

    for documento in documentos:
        fuente = documento.metadata.get("source")

        if fuente not in fuentes_indexadas:
            documentos_nuevos.append(documento)

    return documentos_nuevos

def indexar_documentos_nuevos(chunks):
    """
    Indexa únicamente los chunks cuyos PDFs todavía no están
    almacenados en PostgreSQL + pgvector.
    """

    chunks_nuevos = obtener_documentos_nuevos(chunks)

    if not chunks_nuevos:
        print("No hay chunks nuevos para indexar.")
        return 0

    vectorstore = crear_vectorstore([])

    vectorstore.add_documents(chunks_nuevos)

    print(
        f"Se indexaron {len(chunks_nuevos)} chunks nuevos."
    )

    return len(chunks_nuevos)

def crear_vectorstore(chunks):
    """
    Conecta con el almacén vectorial PostgreSQL + pgvector.
    """

    embeddings = crear_embeddings()
    connection = obtener_conexion()

    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=connection,
        use_jsonb=True,
    )

    return vectorstore