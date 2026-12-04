from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.loader import cargar_documentos
from rag.embeddings import crear_embeddings
from rag.vectorstore import obtener_conexion
from langchain_postgres import PGVector

def main():
    print("1. Cargando PDFs...")
    documentos, _ = cargar_documentos()

    print("2. Dividiendo con chunk_size=500, overlap=100...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
    )
    chunks = splitter.split_documents(documentos)
    print(f"   -> Se generaron {len(chunks)} chunks (antes eran 1432).")

    print("3. Creando nueva colección 'hydrorag_chunk500' en PostgreSQL...")
    embeddings = crear_embeddings()
    
    # OJO: Aquí le decimos que use una colección NUEVA
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name="hydrorag_chunk500", 
        connection=obtener_conexion(),
        use_jsonb=True,
    )

    print("4. Indexando... (esto puede tardar unos minutos)")
    vectorstore.add_documents(chunks)
    print("¡Colección creada exitosamente!")

if __name__ == "__main__":
    main()
