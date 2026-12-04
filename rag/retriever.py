from functools import lru_cache

from rag.vectorstore import crear_vectorstore


@lru_cache(maxsize=1)
def _get_vs():
    return crear_vectorstore([])


def recuperar(pregunta: str, k: int = 10) -> list:
    return _get_vs().similarity_search_with_score(pregunta, k=k)
