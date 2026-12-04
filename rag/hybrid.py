from rank_bm25 import BM25Okapi

from rag.retriever import recuperar


def _tokenizar(texto: str) -> list[str]:
    # Una tokenización simple (separar por espacios) es suficiente para BM25 aquí
    return texto.lower().split()


def buscar_hibrido(
    pregunta: str,
    k_semantico: int = 20,
    k_final: int = 10,
    alpha: float = 0.5,
) -> list:
    """
    Combina la búsqueda semántica (pgvector) con BM25 léxico.
    alpha=0.5 significa 50% peso semántico, 50% peso palabras clave.
    """
    # 1. Traer los mejores 20 candidatos de la base vectorial
    semanticos = recuperar(pregunta, k=k_semantico)

    documentos = [doc for doc, _ in semanticos]
    corpus = [_tokenizar(doc.page_content) for doc in documentos]
    
    # 2. Calcular BM25 sobre esos 20 candidatos
    bm25 = BM25Okapi(corpus)
    scores_bm25 = bm25.get_scores(_tokenizar(pregunta))

    # 3. Normalizar puntuaciones
    max_bm25 = max(scores_bm25) if max(scores_bm25) > 0 else 1.0
    scores_bm25_norm = [s / max_bm25 for s in scores_bm25]

    max_dist = max(s for _, s in semanticos) if semanticos else 1.0
    scores_sem_norm = [1 - (s / max_dist) for _, s in semanticos]

    # 4. Combinar (mayor score = mejor)
    combinados = []
    for i, (doc, _) in enumerate(semanticos):
        score_final = (alpha * scores_sem_norm[i]) + ((1 - alpha) * scores_bm25_norm[i])
        combinados.append((doc, score_final))

    combinados.sort(key=lambda x: x[1], reverse=True)
    return combinados[:k_final]
