import csv
from pathlib import Path
from langchain_postgres import PGVector

from rag.embeddings import crear_embeddings
from rag.vectorstore import obtener_conexion
from rag.hybrid import buscar_hibrido
from rag.reranker import rerank
from tests.mapeo_documentos import MAPEO_DOCUMENTOS
from tests.parse_preguntas import cargar_preguntas

K_FINAL = 10
RUTA_SALIDA = Path("resultados/evaluacion_chunk500.csv")

def normalizar(nombre: str) -> str:
    return Path(nombre).name.lower()

def evaluar_pregunta(p: dict, vectorstore) -> dict:
    # 1. Búsqueda híbrida manual usando esta nueva colección
    semanticos = vectorstore.similarity_search_with_score(p["pregunta"], k=20)
    
    # (Aquí simulamos el híbrido simplificado para no reescribir todo el módulo)
    from rank_bm25 import BM25Okapi
    documentos = [doc for doc, _ in semanticos]
    corpus = [doc.page_content.lower().split() for doc in documentos]
    bm25 = BM25Okapi(corpus)
    scores_bm25 = bm25.get_scores(p["pregunta"].lower().split())
    
    max_bm25 = max(scores_bm25) if max(scores_bm25) > 0 else 1.0
    scores_bm25_norm = [s / max_bm25 for s in scores_bm25]
    
    max_dist = max(s for _, s in semanticos) if semanticos else 1.0
    scores_sem_norm = [1 - (s / max_dist) for _, s in semanticos]
    
    combinados = []
    for i, (doc, _) in enumerate(semanticos):
        score_final = (0.5 * scores_sem_norm[i]) + (0.5 * scores_bm25_norm[i])
        combinados.append((doc, score_final))
    
    combinados.sort(key=lambda x: x[1], reverse=True)
    
    # 2. Reranker
    resultados = rerank(p["pregunta"], combinados[:20], top_k=K_FINAL)

    top_fuentes, top_paginas = [], []
    for doc, _ in resultados:
        top_fuentes.append(Path(doc.metadata.get("source", "")).name)
        top_paginas.append(int(doc.metadata.get("page", -1)) + 1)

    nombres_esperados = [normalizar(MAPEO_DOCUMENTOS[d]) for d in p["documentos"] if d in MAPEO_DOCUMENTOS]
    
    rango_doc = next((i for i, f in enumerate(top_fuentes, start=1) if any(normalizar(f) == n for n in nombres_esperados)), None)
    hit_doc = rango_doc is not None
    rr_doc = 1.0 / rango_doc if rango_doc else 0.0

    paginas_esperadas = set(str(x) for x in p["paginas"])
    rango_pag = None
    if not p["abstencion"] and paginas_esperadas:
        for i, (fuente, pagina) in enumerate(zip(top_fuentes, top_paginas), start=1):
            if any(normalizar(fuente) == n for n in nombres_esperados) and str(pagina) in paginas_esperadas:
                rango_pag = i
                break

    hit_pag = rango_pag is not None if not p["abstencion"] else None
    rr_pag = 1.0 / rango_pag if rango_pag else 0.0

    return {
        "id": p["id"], "abstencion": p["abstencion"],
        "hit_doc": hit_doc, "rr_doc": round(rr_doc, 4),
        "hit_pag": hit_pag, "rr_pag": round(rr_pag, 4),
    }

def main():
    preguntas = cargar_preguntas()
    RUTA_SALIDA.parent.mkdir(exist_ok=True)

    # Conectamos a la NUEVA colección
    embeddings = crear_embeddings()
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name="hydrorag_chunk500", 
        connection=obtener_conexion(),
        use_jsonb=True,
    )

    filas = []
    for p in preguntas:
        print(f"Evaluando {p['id']}...")
        filas.append(evaluar_pregunta(p, vectorstore))

    with RUTA_SALIDA.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)

    no_abst = [f for f in filas if not f["abstencion"]]

    print("\n" + "=" * 70)
    print("RESUMEN CHUNK_SIZE=500 + HÍBRIDO + RERANKER")
    print("=" * 70)
    print(f"Hit@k por documento : {sum(f['hit_doc'] for f in no_abst)}/{len(no_abst)}")
    print(f"Hit@k por pagina    : {sum(bool(f['hit_pag']) for f in no_abst)}/{len(no_abst)}")
    print(f"MRR por pagina      : {sum(f['rr_pag'] for f in no_abst)/len(no_abst):.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
