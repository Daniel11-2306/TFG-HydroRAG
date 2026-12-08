"""Busqueda hibrida real: BM25 sobre TODO el corpus + busqueda vectorial, fusionadas con RRF."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from rag.texto import tokenizar


class BM25:
    def __init__(self, documentos: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = [i for i, _ in documentos]
        self.largos: list[int] = []
        self.indice: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for pos, (_, texto) in enumerate(documentos):
            tokens = tokenizar(texto)
            self.largos.append(len(tokens))
            for termino, n in Counter(tokens).items():
                self.indice[termino].append((pos, n))
        self.promedio = (sum(self.largos) / len(self.largos)) if self.largos else 1.0

    def buscar(self, consulta: str, k: int) -> list[str]:
        puntos: dict[int, float] = defaultdict(float)
        total = len(self.ids)
        for termino in set(tokenizar(consulta)):
            apariciones = self.indice.get(termino)
            if not apariciones:
                continue
            idf = math.log(1 + (total - len(apariciones) + 0.5) / (len(apariciones) + 0.5))
            for pos, n in apariciones:
                norma = self.k1 * (1 - self.b + self.b * self.largos[pos] / (self.promedio or 1))
                puntos[pos] += idf * n * (self.k1 + 1) / (n + norma)
        mejores = sorted(puntos, key=lambda p: (-puntos[p], p))[:k]
        return [self.ids[p] for p in mejores]


def fusion_rrf(listas: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: combina rankings sin tener que normalizar puntuaciones."""
    puntos: dict[str, float] = defaultdict(float)
    for lista in listas:
        for rango, identificador in enumerate(lista, start=1):
            puntos[identificador] += 1.0 / (k + rango)
    return sorted(puntos, key=lambda i: (-puntos[i], i))
