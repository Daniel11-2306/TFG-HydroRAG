from rag.vectorstore import crear_vectorstore


def recuperar(pregunta: str, k: int = 10) -> list:
    vectorstore = crear_vectorstore([])
    return vectorstore.similarity_search_with_score(pregunta, k=k)
