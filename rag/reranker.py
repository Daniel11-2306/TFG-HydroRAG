from sentence_transformers import CrossEncoder

_modelo = None

def _obtener_modelo():
    global _modelo
    if _modelo is None:
        _modelo = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _modelo

def rerank(pregunta: str, resultados_previos: list, top_k: int = 10) -> list:
    if not resultados_previos:
        return []

    documentos = [doc for doc, _ in resultados_previos]
    modelo = _obtener_modelo()
    pares = [(pregunta, doc.page_content) for doc in documentos]
    scores_rerank = modelo.predict(pares)

    reordenados = []
    for doc, score in zip(documentos, scores_rerank):
        reordenados.append((doc, float(score)))

    reordenados.sort(key=lambda x: x[1], reverse=True)
    
    return reordenados[:top_k]
