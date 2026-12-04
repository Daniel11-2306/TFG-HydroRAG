from functools import lru_cache

from sqlalchemy import create_engine, text
from langchain_core.documents import Document

from rag.vectorstore import crear_vectorstore, obtener_conexion


@lru_cache(maxsize=1)
def _get_vs():
    return crear_vectorstore([])


@lru_cache(maxsize=1)
def _get_engine():
    return create_engine(obtener_conexion())


def _buscar_semantico(pregunta: str, k: int):
    return _get_vs().similarity_search_with_score(pregunta, k=k)


def _buscar_fts(pregunta: str, k: int):
    sql = text("""
        SELECT document, cmetadata,
               ts_rank_cd(
                   to_tsvector('spanish', document),
                   plainto_tsquery('spanish', :q)
               ) AS rank
        FROM langchain_pg_embedding
        WHERE collection_id = (
            SELECT uuid FROM langchain_pg_collection
            WHERE name = 'hydrorag_chunk500'
        )
        AND to_tsvector('spanish', document) @@ plainto_tsquery('spanish', :q)
        ORDER BY rank DESC
        LIMIT :k
    """)
    engine = _get_engine()
    with engine.connect() as conn:
        rows = conn.execute(sql, {"q": pregunta, "k": k}).fetchall()
    return [
        (Document(page_content=r.document, metadata=r.cmetadata), float(r.rank))
        for r in rows
    ]


def buscar_hibrido(
    pregunta: str,
    k_semantico: int = 20,
    k_final: int = 10,
    alpha: float = 0.5,
) -> list:
    sem = _buscar_semantico(pregunta, k_semantico)

    try:
        fts = _buscar_fts(pregunta, max(k_semantico, 30))
    except Exception as e:
        print(f"[hybrid] FTS fallo ({e}); usando solo semantico")
        fts = []

    if sem:
        max_d = max((s for _, s in sem), default=1.0) or 1.0
        sem_norm = [(d, 1.0 - (s / max_d)) for d, s in sem]
    else:
        sem_norm = []

    if fts:
        max_r = max((r for _, r in fts), default=1.0) or 1.0
        fts_norm = [(d, r / max_r) for d, r in fts]
    else:
        fts_norm = []

    scores, docs = {}, {}
    for d, s in sem_norm:
        key = (d.metadata.get("source"), d.metadata.get("page"), d.page_content[:80])
        scores[key] = alpha * s
        docs[key] = d
    for d, s in fts_norm:
        key = (d.metadata.get("source"), d.metadata.get("page"), d.page_content[:80])
        scores[key] = scores.get(key, 0.0) + (1 - alpha) * s
        docs[key] = d

    combinados = sorted(
        ((docs[k], v) for k, v in scores.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    return combinados[:k_final]
