import csv
from pathlib import Path

from rag.hybrid import buscar_hibrido
from rag.reranker import rerank
from tests.mapeo_documentos import MAPEO_DOCUMENTOS
from tests.parse_preguntas import cargar_preguntas

K_FINAL = 10
RUTA_SALIDA = Path("resultados/evaluacion_reranker.csv")

def normalizar(nombre: str) -> str:
    return Path(nombre).name.lower()

def evaluar_pregunta(p: dict) -> dict:
    # 1. Buscamos un "pool" grande de candidatos (Top 30)
    candidatos = buscar_hibrido(p["pregunta"], k_semantico=30, k_final=30)
    
    # 2. El Reranker los lee y selecciona el Top 10 definitivo
    resultados = rerank(p["pregunta"], candidatos, top_k=K_FINAL)

    top_fuentes, top_paginas, top_scores = [], [], []

    for doc, score in resultados:
        top_fuentes.append(Path(doc.metadata.get("source", "")).name)
        top_paginas.append(int(doc.metadata.get("page", -1)) + 1)
        top_scores.append(round(float(score), 4))

    nombres_esperados = [
        normalizar(MAPEO_DOCUMENTOS[d]) for d in p["documentos"] if d in MAPEO_DOCUMENTOS
    ]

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
        "id": p["id"], "nivel": p["nivel"], "abstencion": p["abstencion"],
        "hit_doc": hit_doc, "rango_doc": rango_doc, "rr_doc": round(rr_doc, 4),
        "hit_pag": hit_pag, "rango_pag": rango_pag, "rr_pag": round(rr_pag, 4),
    }

def main():
    preguntas = cargar_preguntas()
    RUTA_SALIDA.parent.mkdir(exist_ok=True)

    filas = [evaluar_pregunta(p) for p in preguntas]

    with RUTA_SALIDA.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)

    no_abst = [f for f in filas if not f["abstencion"]]

    print("\n" + "=" * 70)
    print(f"RESUMEN HIBRIDO + RERANKER - {len(filas)} preguntas")
    print("=" * 70)
    print(f"Hit@k por documento : {sum(f['hit_doc'] for f in no_abst)}/{len(no_abst)}")
    print(f"Hit@k por pagina    : {sum(bool(f['hit_pag']) for f in no_abst)}/{len(no_abst)}")
    print(f"MRR por documento   : {sum(f['rr_doc'] for f in no_abst)/len(no_abst):.4f}")
    print(f"MRR por pagina      : {sum(f['rr_pag'] for f in no_abst)/len(no_abst):.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
